//! Finds newer releases on GitHub, and replaces the running program with one.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

const LATEST: &str = "https://api.github.com/repos/CrusherD2/Joobitz/releases/latest";
/// Where a person can download any version.
pub const RELEASES_PAGE: &str = "https://github.com/CrusherD2/Joobitz/releases";
const PROGRAMS: [&str; 2] = ["joobitz.exe", "joobitz-cli.exe"];
const LARGEST_DOWNLOAD: u64 = 200 << 20;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Release {
    tag_name: String,
    pub html_url: String,
    #[serde(default)]
    pub body: Option<String>,
    assets: Vec<Asset>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Asset {
    name: String,
    browser_download_url: String,
    /// `sha256:` and the file's hash.
    digest: Option<String>,
}

impl Release {
    pub fn version(&self) -> &str {
        self.tag_name.trim_start_matches('v')
    }

    fn studio(&self) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name.starts_with("Joobitz-Studio-") && a.name.ends_with("-windows.zip"))
    }

    /// Whether this program can replace itself with this release.
    pub fn can_install(&self) -> bool {
        cfg!(windows) && self.studio().is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum State {
    #[default]
    Unknown,
    Checking,
    UpToDate,
    Available(Release),
    Installing(Release),
    /// The new program is in place and runs from the next start.
    Installed(Release),
    Failed(String),
}

/// Checks and installs in the background.
#[derive(Default)]
pub struct Updater {
    pub state: State,
    done: Option<Receiver<State>>,
}

impl Updater {
    pub fn check(&mut self, ctx: &egui::Context) {
        if self.done.is_some() || matches!(self.state, State::Installed(_)) {
            return;
        }
        self.state = State::Checking;
        self.run(ctx, || match latest() {
            Ok(release) if is_newer(release.version(), env!("CARGO_PKG_VERSION")) => State::Available(release),
            Ok(_) => State::UpToDate,
            Err(e) => State::Failed(format!("Couldn't check for updates: {e:#}")),
        });
    }

    pub fn install(&mut self, ctx: &egui::Context) {
        let State::Available(release) = self.state.clone() else { return };
        self.state = State::Installing(release.clone());
        self.run(ctx, move || {
            let installed = download(&release).and_then(|zip| {
                install(&zip, &std::env::current_exe().context("the program's own file wasn't found")?)
            });
            match installed {
                Ok(()) => State::Installed(release),
                Err(e) => State::Failed(format!("Couldn't update: {e:#}")),
            }
        });
    }

    fn run(&mut self, ctx: &egui::Context, work: impl FnOnce() -> State + Send + 'static) {
        let (sender, receiver) = channel();
        let ctx = ctx.clone();
        self.done = Some(receiver);
        std::thread::spawn(move || {
            let _ = sender.send(work());
            ctx.request_repaint();
        });
    }

    /// Takes in what the background work found. True when the state just changed.
    pub fn poll(&mut self) -> bool {
        use std::sync::mpsc::TryRecvError;
        let Some(receiver) = &self.done else { return false };
        self.state = match receiver.try_recv() {
            Ok(state) => state,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => State::Failed("The update stopped unexpectedly".into()),
        };
        self.done = None;
        true
    }
}

fn agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
    let tls = TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .https_only(true)
        .user_agent("Joobitz")
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_global(Some(Duration::from_secs(600)))
        .build()
        .into()
}

fn latest() -> Result<Release> {
    let mut response = match agent().get(LATEST).call() {
        Ok(response) => response,
        Err(ureq::Error::StatusCode(403 | 429)) => bail!("GitHub is getting too many requests, try again later"),
        Err(e) => return Err(e.into()),
    };
    Ok(serde_json::from_str(&response.body_mut().read_to_string()?)?)
}

fn download(release: &Release) -> Result<Vec<u8>> {
    let asset = release.studio().ok_or_else(|| anyhow!("this release has no Windows download"))?;
    let digest = asset.digest.as_deref().and_then(|d| d.strip_prefix("sha256:"));
    let digest = digest.ok_or_else(|| anyhow!("the download can't be verified"))?;
    let mut response = agent().get(&asset.browser_download_url).call()?;
    let zip = response.body_mut().with_config().limit(LARGEST_DOWNLOAD).read_to_vec()?;
    let actual: String = Sha256::digest(&zip).iter().map(|b| format!("{b:02x}")).collect();
    if !actual.eq_ignore_ascii_case(digest) {
        bail!("the download is damaged, try again");
    }
    Ok(zip)
}

/// Numbers of a version such as `v0.2.1`. Anything after a `-` marks a test version.
fn numbers(version: &str) -> Option<Vec<u32>> {
    let version = version.trim_start_matches('v').split(['-', '+']).next()?;
    let mut numbers = version.split('.').map(|n| n.parse().ok()).collect::<Option<Vec<u32>>>()?;
    numbers.resize(numbers.len().max(3), 0);
    Some(numbers)
}

fn is_newer(version: &str, than: &str) -> bool {
    matches!((numbers(version), numbers(than)), (Some(a), Some(b)) if a > b)
}

fn beside(program: &Path, extension: &str) -> PathBuf {
    program.with_extension(extension)
}

/// Puts the programs in `zip` where `running` is. Windows lets a running program be renamed but
/// not overwritten, so the old one is moved aside and removed at the next start.
fn install(zip: &[u8], running: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(Cursor::new(zip))?;
    let folder = running.parent().context("the program's folder wasn't found")?;
    let mut programs = Vec::new();
    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let name = file.name().rsplit(['/', '\\']).next().unwrap_or_default().to_string();
        // The program may have been renamed, and the command line tool is only updated if it's there.
        let target = match PROGRAMS.iter().position(|p| *p == name) {
            Some(0) => running.to_path_buf(),
            Some(_) if folder.join(&name).is_file() => folder.join(&name),
            _ => continue,
        };
        let mut data = Vec::new();
        file.by_ref().take(LARGEST_DOWNLOAD).read_to_end(&mut data)?;
        if !data.starts_with(b"MZ") {
            bail!("{name} in the download isn't a program");
        }
        programs.push((target, data));
    }
    if !programs.iter().any(|(target, _)| target == running) {
        bail!("the download doesn't contain Joobitz");
    }

    // Everything that can run out of space or permission happens before anything is replaced.
    for (target, data) in &programs {
        let written = std::fs::write(beside(target, "new"), data);
        if let Err(e) = written {
            for (target, _) in &programs {
                let _ = std::fs::remove_file(beside(target, "new"));
            }
            return Err(anyhow!(e).context(format!("can't write to {}", folder.display())));
        }
    }
    let mut replaced: Vec<&Path> = Vec::new();
    for (target, _) in &programs {
        if let Err(e) = swap(target) {
            for target in replaced {
                let _ = std::fs::rename(target, beside(target, "new"));
                let _ = std::fs::rename(beside(target, "old"), target);
            }
            for (target, _) in &programs {
                let _ = std::fs::remove_file(beside(target, "new"));
            }
            return Err(e);
        }
        replaced.push(target);
    }
    Ok(())
}

fn swap(target: &Path) -> Result<()> {
    let (new, old) = (beside(target, "new"), beside(target, "old"));
    let _ = std::fs::remove_file(&old);
    let blocked = || format!("can't replace {}", target.display());
    std::fs::rename(target, &old).with_context(blocked)?;
    if let Err(e) = std::fs::rename(&new, target) {
        let _ = std::fs::rename(&old, target);
        return Err(anyhow!(e).context(blocked()));
    }
    Ok(())
}

/// Removes the previous version after an update. It may still be closing, so this tries for a while.
pub fn remove_old_version() {
    let Ok(running) = std::env::current_exe() else { return };
    let old: Vec<PathBuf> = PROGRAMS[1..]
        .iter()
        .map(|p| running.with_file_name(p))
        .chain([running.clone()])
        .map(|p| beside(&p, "old"))
        .filter(|p| p.is_file())
        .collect();
    if old.is_empty() {
        return;
    }
    std::thread::spawn(move || {
        for _ in 0..20 {
            if old.iter().filter(|p| p.is_file()).all(|p| std::fs::remove_file(p).is_ok()) {
                return;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    });
}

#[cfg(test)]
pub fn sample_release() -> Release {
    Release {
        tag_name: "v99.1.0".into(),
        html_url: format!("{RELEASES_PAGE}/tag/v99.1.0"),
        body: None,
        assets: vec![Asset {
            name: "Joobitz-Studio-v99.1.0-windows.zip".into(),
            browser_download_url: String::new(),
            digest: None,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn compares_versions_as_numbers() {
        assert!(is_newer("v0.10.0", "0.9.9"));
        assert!(is_newer("0.2", "0.1.9"));
        assert!(!is_newer("v0.2.0", "0.2.0"));
        assert!(!is_newer("0.2", "0.2.0"));
        assert!(!is_newer("0.1.9", "0.2.0"));
        assert!(!is_newer("nightly", "0.2.0"));
    }

    fn zip_of(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, data) in files {
            zip.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    #[test]
    fn replaces_the_program_and_keeps_it_when_the_download_is_wrong() {
        let folder = std::env::temp_dir().join(format!("joobitz_update_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let running = folder.join("My Joobitz.exe");
        std::fs::write(&running, "MZ old").unwrap();
        let read = |name: &str| std::fs::read(folder.join(name)).ok();

        assert!(install(&zip_of(&[("a/README.md", b"hi")]), &running).is_err());
        assert!(install(&zip_of(&[("a/joobitz.exe", b"<html>")]), &running).is_err());
        assert!(install(b"not a zip", &running).is_err());
        assert_eq!(read("My Joobitz.exe").unwrap(), b"MZ old");

        let new = zip_of(&[("a/joobitz-cli.exe", b"MZ cli"), ("a/joobitz.exe", b"MZ new"), ("a/README.md", b"hi")]);
        install(&new, &running).unwrap();
        assert_eq!(read("My Joobitz.exe").unwrap(), b"MZ new");
        assert_eq!(read("My Joobitz.old").unwrap(), b"MZ old");
        assert_eq!((read("joobitz-cli.exe"), read("README.md"), read("My Joobitz.new")), (None, None, None));

        // The program is running when it replaces itself, which Windows is strict about.
        #[cfg(windows)]
        let mut process = {
            let ping = PathBuf::from(std::env::var("SystemRoot").unwrap()).join("System32/ping.exe");
            std::fs::copy(ping, &running).unwrap();
            let command = &mut std::process::Command::new(&running);
            command.args(["-n", "30", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap()
        };
        std::fs::write(folder.join("joobitz-cli.exe"), "MZ old cli").unwrap();
        install(&new, &running).unwrap();
        assert_eq!(read("joobitz-cli.exe").unwrap(), b"MZ cli");
        assert_eq!(read("My Joobitz.exe").unwrap(), b"MZ new");
        #[cfg(windows)]
        {
            assert!(process.try_wait().unwrap().is_none(), "still running");
            process.kill().unwrap();
            process.wait().unwrap();
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Windows keeps telling a program where it was started from after its file is moved aside, so
    /// a restart runs the new version. The program here is a copy of this test.
    #[test]
    #[cfg(windows)]
    fn a_replaced_program_restarts_as_the_new_one() {
        let folder = std::env::temp_dir().join(format!("joobitz_restart_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let program = folder.join("joobitz.exe");
        std::fs::copy(std::env::current_exe().unwrap(), &program).unwrap();
        let replaced = std::process::Command::new(&program)
            .args(["--ignored", "--exact", "update::tests::replace_myself"])
            .output()
            .unwrap();
        assert!(replaced.status.success(), "{}", String::from_utf8_lossy(&replaced.stdout));
        assert!(String::from_utf8_lossy(&replaced.stdout).contains("1 passed"));
        assert!(folder.join("joobitz.old").is_file());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Run by the test above, never by itself.
    #[test]
    #[ignore]
    fn replace_myself() {
        let running = std::env::current_exe().unwrap();
        if running.file_name().unwrap() != "joobitz.exe" {
            return;
        }
        install(&zip_of(&[("a/joobitz.exe", b"MZ new")]), &running).unwrap();
        let restarted = std::env::current_exe().unwrap();
        assert_eq!(std::fs::read(restarted).unwrap(), b"MZ new");
    }

    /// Needs the internet: `cargo test -- --ignored finds_and_downloads`
    #[test]
    #[ignore]
    fn finds_and_downloads_the_published_release() {
        let release = latest().unwrap();
        assert!(release.can_install());
        let folder = std::env::temp_dir().join(format!("joobitz_download_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let running = folder.join("joobitz.exe");
        std::fs::write(&running, "MZ old").unwrap();
        install(&download(&release).unwrap(), &running).unwrap();
        assert!(std::fs::metadata(&running).unwrap().len() > 1_000_000);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
