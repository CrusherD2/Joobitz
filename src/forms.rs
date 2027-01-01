//! Which colors and power-ups a character can be previewed in. The game changes them by showing
//! one frame of its `*_switch_ftp` animations, so the preview does the same and edits nothing.

use joobitz_formats::bfres::{BfresFile, MaterialAnim};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hero {
    /// The blue and the yellow toad share their models.
    Toads,
    Mario,
    Luigi,
    Toadette,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flower {
    Fire,
    Ice,
}

/// What is previewed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Form {
    pub yellow: bool,
    pub flower: Option<Flower>,
}

/// The name of a player model in parts: `PLKB_model` is the propeller suit `PL` of the toads `K`,
/// and its body `B`.
fn parts(model: &str) -> Option<(&str, char)> {
    let name = model.strip_suffix("_model")?.strip_suffix(['B', 'H', 'C'])?;
    let hero = name.chars().last().filter(|c| "KMLC".contains(*c))?;
    let suit = &name[..name.len() - 1];
    ["", "S", "M", "P", "PL"].contains(&suit).then_some((suit, hero))
}

/// Who these models are. Only toads have a fourth body texture.
pub fn hero(bfres: &BfresFile) -> Option<Hero> {
    let has = |name: &str| bfres.models.iter().any(|m| m.name == name);
    let textures = bfres.bntx.as_ref()?;
    if textures.get("player_body.3").is_some() {
        return Some(Hero::Toads);
    }
    textures.get("player_body.1")?;
    [("MB_model", Hero::Mario), ("LB_model", Hero::Luigi), ("CB_model", Hero::Toadette)]
        .into_iter()
        .find(|(model, _)| has(model))
        .map(|(_, hero)| hero)
}

/// Whether this model has fire and ice colors. The suits don't.
pub fn has_flowers(model: &str) -> bool {
    parts(model).is_some_and(|(suit, _)| matches!(suit, "" | "S"))
}

/// The animations that give `model`, and the head that goes with it, the look of `form`, each with
/// the frame to show. They also half close the eyes of the yellow toad with a flower. In the game
/// the animation that blinks covers that up, so it is left out here.
pub fn looks(bfres: &BfresFile, model: &str, form: Form) -> Vec<(MaterialAnim, f32)> {
    let Some((suit, hero)) = parts(model) else { return Vec::new() };
    let toad = hero == 'K';
    let color = if toad && form.yellow { 1 } else { 0 };
    let (owner, frame) = if has_flowers(model) {
        let flower = form.flower.map_or(0, |flower| flower as usize + 1);
        // Mario and Luigi share theirs.
        let owner = if matches!(hero, 'M' | 'L') { "P".into() } else { hero.to_string() };
        (owner, 3 * color + flower)
    } else if toad {
        (format!("{suit}K"), color)
    } else {
        return Vec::new();
    };
    ['B', 'H', 'C']
        .into_iter()
        .filter_map(|part| {
            let names = [format!("{owner}{part}_switch_ftp"), format!("{owner}{part}_model_switch_ftp")];
            bfres.material_anims.iter().find(|a| names.contains(&a.name))
        })
        .map(|anim| {
            let mut anim = anim.clone();
            anim.entries.retain(|entry| !entry.material_name.contains("eye"));
            (anim, frame as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names() {
        assert_eq!(parts("KB_model"), Some(("", 'K')));
        assert_eq!(parts("MC_model"), Some(("", 'M')), "Mario's cap, not Toadette");
        assert_eq!(parts("PLKH_model"), Some(("PL", 'K')));
        assert_eq!(parts("PLB_model"), Some(("P", 'L')), "Luigi as a penguin");
        assert_eq!(parts("PLLB_model"), Some(("PL", 'L')));
        assert_eq!(parts("peach_model"), None);
        assert!(has_flowers("SMB_model") && !has_flowers("MMB_model"));
    }
}
