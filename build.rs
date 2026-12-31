fn main() {
    if cfg!(target_os = "windows") {
        println!("cargo:rerun-if-changed=assets/joobitz_logo.ico");
        let mut res = winres::WindowsResource::new();
        res.set_icon("assets/joobitz_logo.ico");
        res.set("ProductName", "Joobitz");
        res.set(
            "FileDescription",
            "Joobitz — New Super Mario Bros. U Deluxe Modding Studio",
        );
        res.set("ProductVersion", env!("CARGO_PKG_VERSION"));
        res.set("FileVersion", env!("CARGO_PKG_VERSION"));

        if let Err(e) = res.compile() {
            eprintln!("Warning: Failed to embed Windows resources: {e}");
        }
    }
}
