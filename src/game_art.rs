//! The icons on the frame around the window, and the coins, pipe and goal flag on the timeline,
//! which are cut out of the same picture. Joobitz comes with icons of its own. The game's can be
//! read from the user's copy of it, but are never included.

use anyhow::{Context, Result};
use egui::{Color32, ColorImage, Painter, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use image::RgbaImage;
use image::imageops::{self, FilterType};
use joobitz_formats::bntx::BntxFile;
use joobitz_formats::sarc::SarcArchive;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};

/// Where the game keeps its menus, in its romfs folder.
const MENUS: &str = "Pack/Layout.pack";
/// The game's pictures in the order of `Forms`: the menu each is in, and its name.
const GAME_FORMS: [(&str, &str); 7] = [
    ("PaCharacterIcon_01", "CharaIconBKino_00"),
    ("PaCharacterIcon_01", "CharaIconYKino_00"),
    ("PaCharacterIcon_01", "CharaIconMario_00"),
    ("PaCharacterIcon_01", "CharaIconLuigi_00"),
    ("PaCharacterIcon_01", "CharaIconKinopiko_00"),
    ("ItemStockConfirm", "FireFlower_00"),
    ("ItemStockConfirm", "IceFlower_00"),
];
/// Pixels of those pictures.
const FORM_SIZE: u32 = 128;
const OWN_ICONS: &[u8] = include_bytes!("../assets/icons.png");
/// Square pictures in the order of `Forms`.
const OWN_FORMS: &[u8] = include_bytes!("../assets/forms.png");
const OWN_PLACES: Places =
    Places { coin: [510, 17, 180, 206], pipe: [737, 861, 206, 198], flag: [156, 857, 168, 206] };
const GAME_PLACES: Places =
    Places { coin: [845, 793, 238, 280], pipe: [300, 511, 80, 80], flag: [1023, 686, 82, 101] };
/// Pixels per point of the icons on the timeline.
const DETAIL: f32 = 2.0;
/// Around those icons, in points.
const OUTLINE: f32 = 2.0;

/// Where some icons are in a pattern: left, top, width and height.
struct Places {
    coin: [u32; 4],
    pipe: [u32; 4],
    flag: [u32; 4],
}

pub struct Icons {
    /// White on nothing, repeating.
    pub pattern: TextureHandle,
    pub coin: Icon,
    pub pipe: Icon,
    pub flag: Icon,
    pub forms: Forms,
    pub from_game: bool,
}

/// Pictures of characters and items.
pub struct Forms {
    pub blue_toad: TextureHandle,
    pub yellow_toad: TextureHandle,
    pub mario: TextureHandle,
    pub luigi: TextureHandle,
    pub toadette: TextureHandle,
    pub fire: TextureHandle,
    pub ice: TextureHandle,
}

impl Forms {
    fn own(ctx: &egui::Context) -> Self {
        let sheet = image::load_from_memory(OWN_FORMS).expect("the built-in pictures are a picture").to_rgba8();
        Self::new(ctx, |i| imageops::crop_imm(&sheet, i as u32 * FORM_SIZE, 0, FORM_SIZE, FORM_SIZE).to_image())
    }

    fn new(ctx: &egui::Context, picture: impl Fn(usize) -> RgbaImage) -> Self {
        let [blue_toad, yellow_toad, mario, luigi, toadette, fire, ice] = std::array::from_fn(|i| {
            // Drawn at about a third of its size, so it is made smaller here, where that is smooth.
            let small = imageops::resize(&picture(i), FORM_SIZE * 9 / 16, FORM_SIZE * 9 / 16, FilterType::Triangle);
            ctx.load_texture(format!("form_{i}"), color_image(&small), TextureOptions::LINEAR)
        });
        Self { blue_toad, yellow_toad, mario, luigi, toadette, fire, ice }
    }
}

impl Icons {
    /// The ones that come with Joobitz.
    pub fn own(ctx: &egui::Context) -> Self {
        let pattern = image::load_from_memory(OWN_ICONS).expect("the built-in icons are a picture").to_rgba8();
        Self::new(ctx, &pattern, &OWN_PLACES, Forms::own(ctx), false)
    }

    fn new(ctx: &egui::Context, pattern: &RgbaImage, places: &Places, forms: Forms, from_game: bool) -> Self {
        // Half the size, as it is drawn small.
        let small = imageops::resize(pattern, 960, 540, FilterType::Triangle);
        Self {
            pattern: ctx.load_texture("icon_pattern", color_image(&small), TextureOptions::LINEAR_REPEAT),
            coin: Icon::cut(ctx, "coin", pattern, places.coin, 22.0),
            pipe: Icon::cut(ctx, "pipe", pattern, places.pipe, 36.0),
            flag: Icon::cut(ctx, "flag", pattern, places.flag, 48.0),
            forms,
            from_game,
        }
    }
}

/// White, to be drawn in any color, and its outline, which also fills its gaps.
pub struct Icon {
    icon: TextureHandle,
    outline: TextureHandle,
}

impl Icon {
    /// Cuts an icon out of the pattern, `points` high.
    fn cut(ctx: &egui::Context, name: &str, pattern: &RgbaImage, [x, y, width, height]: [u32; 4], points: f32) -> Self {
        let icon = imageops::crop_imm(pattern, x, y, width, height).to_image();
        let height = points * DETAIL;
        let width = icon.width() as f32 * height / icon.height() as f32;
        let icon = imageops::resize(&icon, width.round() as u32, height as u32, FilterType::Triangle);
        // Room for the outline.
        let reach = OUTLINE * DETAIL;
        let edge = reach.ceil() as u32 + 1;
        let (width, height) = (icon.width() + 2 * edge, icon.height() + 2 * edge);
        let mut padded = RgbaImage::new(width, height);
        imageops::replace(&mut padded, &icon, i64::from(edge), i64::from(edge));
        let around = edge as i32;
        let outline = RgbaImage::from_fn(width, height, |x, y| {
            let mut alpha = 0.0f32;
            for dy in -around..=around {
                for dx in -around..=around {
                    let (x, y) = (x as i32 + dx, y as i32 + dy);
                    if x >= 0 && y >= 0 && x < width as i32 && y < height as i32 {
                        // Fades over the last pixel.
                        let near = (reach + 0.5 - ((dx * dx + dy * dy) as f32).sqrt()).clamp(0.0, 1.0);
                        alpha = alpha.max(near * f32::from(padded.get_pixel(x as u32, y as u32)[3]));
                    }
                }
            }
            image::Rgba([255, 255, 255, alpha as u8])
        });
        let load = |part: &str, image| {
            ctx.load_texture(format!("icon_{name}_{part}"), color_image(image), TextureOptions::LINEAR)
        };
        Self { icon: load("icon", &padded), outline: load("outline", &outline) }
    }

    /// With the middle of its lower edge at `foot`.
    pub fn paint(&self, painter: &Painter, foot: Pos2, color: Color32, outline: Color32) {
        let size = self.icon.size_vec2() / DETAIL;
        let center = foot - Vec2::Y * (0.5 * size.y - (OUTLINE * DETAIL).ceil() / DETAIL);
        let rect = Rect::from_center_size(center, size);
        let whole = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(self.outline.id(), rect, whole, outline);
        painter.image(self.icon.id(), rect, whole, color);
    }
}

fn color_image(image: &RgbaImage) -> ColorImage {
    ColorImage::from_rgba_unmultiplied([image.width() as usize, image.height() as usize], image.as_raw())
}

/// The menus of the game that `file` is part of.
pub fn find_menus(file: &Path) -> Option<PathBuf> {
    file.ancestors().skip(1).map(|folder| folder.join(MENUS)).find(|path| path.is_file())
}

fn read_archive(path: &Path) -> Result<SarcArchive> {
    let bytes = std::fs::read(path).with_context(|| format!("Couldn't read {}", path.display()))?;
    Ok(SarcArchive::from_szs_or_sarc(&bytes)?.0)
}

/// The textures of one of the game's menus.
fn read_textures(menus: &SarcArchive, menu: &str) -> Result<BntxFile> {
    let file = menus.get(&format!("Layout/{menu}.Nin_NX_NVN.szs")).with_context(|| format!("{menu} isn't in this file"))?;
    let (file, _) = SarcArchive::from_szs_or_sarc(file)?;
    let textures = file.entries.iter().filter_map(|part| SarcArchive::from_bytes(&part.data).ok()).find_map(|part| {
        part.entries.into_iter().find(|entry| BntxFile::is_bntx(&entry.data))
    });
    BntxFile::from_bytes(&textures.with_context(|| format!("{menu} has no textures"))?.data)
}

/// The pattern of the game's start screen.
fn read_pattern(menus: &SarcArchive) -> Result<RgbaImage> {
    let textures = read_textures(menus, "BootSceneDL")?.textures;
    let pattern = textures.iter().find(|t| t.name.starts_with("Pattern")).context("The game's start screen has no pattern")?;
    let pattern = pattern.decode_rgba8()?;
    anyhow::ensure!(pattern.dimensions() == (1920, 1080), "The game's start screen has another pattern");
    Ok(pattern)
}

fn read_forms(menus: &SarcArchive) -> Result<Vec<RgbaImage>> {
    let mut read: Vec<(&str, BntxFile)> = Vec::new();
    let mut pictures = Vec::new();
    for (menu, name) in GAME_FORMS {
        if read.last().is_none_or(|(last, _)| *last != menu) {
            read.push((menu, read_textures(menus, menu)?));
        }
        let textures = &read.last().unwrap().1.textures;
        let picture = textures.iter().find(|t| t.name.starts_with(name)).with_context(|| format!("no {name}"))?;
        pictures.push(square(&picture.decode_rgba8()?));
    }
    Ok(pictures)
}

/// Cuts off the empty edges, and fits the rest in a square.
fn square(image: &RgbaImage) -> RgbaImage {
    let solid = || image.enumerate_pixels().filter(|(_, _, pixel)| pixel[3] > 8);
    let mut out = RgbaImage::new(FORM_SIZE, FORM_SIZE);
    let (Some(left), Some(top)) = (solid().map(|p| p.0).min(), solid().map(|p| p.1).min()) else { return out };
    let (width, height) = (solid().map(|p| p.0).max().unwrap() - left + 1, solid().map(|p| p.1).max().unwrap() - top + 1);
    let scale = FORM_SIZE as f32 / width.max(height) as f32;
    let size = |n: u32| ((n as f32 * scale).round() as u32).clamp(1, FORM_SIZE);
    let part = imageops::crop_imm(image, left, top, width, height).to_image();
    let part = imageops::resize(&part, size(width), size(height), FilterType::Triangle);
    let (x, y) = ((FORM_SIZE - part.width()) / 2, (FORM_SIZE - part.height()) / 2);
    imageops::replace(&mut out, &part, i64::from(x), i64::from(y));
    out
}

fn read_icons(menus: &Path, ctx: &egui::Context) -> Result<Icons> {
    let menus = read_archive(menus)?;
    let pattern = read_pattern(&menus)?;
    let forms = match read_forms(&menus) {
        Ok(pictures) => Forms::new(ctx, |i| pictures[i].clone()),
        Err(e) => {
            eprintln!("Kept Joobitz's pictures of characters: {e:#}");
            Forms::own(ctx)
        }
    };
    Ok(Icons::new(ctx, &pattern, &GAME_PLACES, forms, true))
}

/// Reads the game's icons without holding up the window.
pub fn load(menus: PathBuf, ctx: egui::Context) -> Receiver<(PathBuf, Result<Icons>)> {
    let (send, receive) = channel();
    std::thread::spawn(move || {
        let icons = read_icons(&menus, &ctx);
        let _ = send.send((menus, icons));
        ctx.request_repaint();
    });
    receive
}
