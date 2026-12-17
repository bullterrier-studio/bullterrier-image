//! The numbers of a recipe by address (`Recipe::parameters`, `parameter`, `with_value`, `with_values`): what a sweep varies. Expected values
//! are worked out by hand from the recipe and the ranges the effects, regions and frame document.

use bullterrier_image::params::Color;
use bullterrier_image::region::{
    Band, Bands, ColorRange, Components, LinearGradient, RadialGradient, Shards, Subject, Svg,
};
use bullterrier_image::{
    Drive, Each, Entry, Error, Frame, Home, Layer, Options, ParameterKind, Photo, Picture, Presets, Recipe, Region,
    Setting, Step,
};
use serde_json::{Value, json};

use crate::common::Outcome;

fn addresses(recipe: &Recipe) -> Result<Vec<String>, Error> {
    Ok(recipe.parameters()?.into_iter().map(|number| number.address).collect())
}

fn json(recipe: &Recipe) -> Result<Value, serde_json::Error> {
    serde_json::to_value(recipe)
}

fn refused(result: Result<Recipe, Error>) -> String {
    result.err().map(|error| error.to_string()).unwrap_or_default()
}

/// A number as a setting.
fn n(value: f64) -> Setting {
    Setting::Number(value)
}

fn pulse() -> Recipe {
    Recipe::new([Step::new("grade").param("exposure", 0.3)])
}

#[test]
fn a_step_has_the_numbers_its_effect_declares_then_its_opacity() -> Outcome {
    let found = addresses(&pulse())?;
    assert_eq!(found.first().map(String::as_str), Some("grade.temperature"));
    let at = |address: &str| found.iter().position(|found| found == address);
    assert_eq!(
        at("grade.opacity").map(|opacity| opacity + 1),
        at("frame.angle"),
        "opacity ends the step's numbers"
    );
    assert!(found.contains(&"grade.contrast".to_owned()), "{found:?}");
    assert!(
        found.contains(&"frame.angle".to_owned()),
        "the frame's numbers end the list: {found:?}"
    );
    let exposure = pulse().parameter("grade.exposure")?;
    assert!(
        !exposure.whole && !exposure.cyclic && exposure.min < Some(0.0) && exposure.max > Some(0.0),
        "{exposure:?}"
    );
    Ok(())
}

#[test]
fn a_step_is_addressed_by_its_name_its_effect_or_the_effect_and_its_number() -> Outcome {
    let two = Recipe::new([
        Step::new("grade").param("exposure", 0.1),
        Step::new("grade").param("exposure", 0.2),
        Step::new("pixel_grid"),
    ]);
    let found = addresses(&two)?;
    assert!(found.contains(&"grade#1.exposure".to_owned()) && found.contains(&"grade#2.exposure".to_owned()));
    assert!(
        found.iter().any(|address| address.starts_with("pixel_grid.")),
        "{found:?}"
    );
    let changed = two.with_value("grade#2.exposure", 0.9, &Presets::new())?;
    assert_eq!(json(&changed)?["steps"][1]["params"]["exposure"], json!(0.9));
    assert_eq!(
        json(&changed)?["steps"][0]["params"]["exposure"],
        json!(0.1),
        "the other step is left"
    );
    let ambiguous = refused(two.with_value("grade.exposure", 0.5, &Presets::new()));
    assert!(
        ambiguous.contains("2 'grade' steps") && ambiguous.contains("grade#1.exposure, grade#2.exposure"),
        "{ambiguous}"
    );
    let beyond = refused(two.with_value("grade#3.exposure", 0.5, &Presets::new()));
    assert!(beyond.contains("no step 'grade#3'"), "{beyond}");
    let (mut first, mut second) = (
        Step::new("grade").param("exposure", 0.1),
        Step::new("grade").param("exposure", 0.2),
    );
    (first.name, second.name) = (Some("one".to_owned()), Some("two".to_owned()));
    let both = Recipe::new([first, second]);
    let second_one = both.with_value("grade#2.exposure", 0.8, &Presets::new())?;
    assert_eq!(
        json(&second_one)?["steps"][1]["params"]["exposure"],
        json!(0.8),
        "by effect and number, though named"
    );
    assert_eq!(json(&second_one)?["steps"][0]["params"]["exposure"], json!(0.1));
    let mut named = Step::new("grade").param("exposure", 0.1);
    named.name = Some("pulse".to_owned());
    let by_name = Recipe::new([named]);
    assert!(addresses(&by_name)?.contains(&"pulse.exposure".to_owned()));
    assert_eq!(
        by_name.parameter("grade.exposure")?.address,
        "pulse.exposure",
        "the only step of its effect, though named"
    );
    Ok(())
}

#[test]
fn a_value_is_set_in_a_copy_and_a_whole_number_takes_only_a_whole_value() -> Outcome {
    let original = pulse();
    let changed = original.with_value("grade.exposure", -1.5, &Presets::new())?;
    assert_eq!(json(&changed)?["steps"][0]["params"]["exposure"], json!(-1.5));
    assert_eq!(
        json(&original)?["steps"][0]["params"]["exposure"],
        json!(0.3),
        "the original is left as it is"
    );
    let whole = Recipe::new([Step::new("slice_shift")]);
    let bands = whole.parameter("slice_shift.bands")?;
    assert!(bands.whole, "{bands:?}");
    assert_eq!(
        json(&whole.with_value("slice_shift.bands", 6.0, &Presets::new())?)?["steps"][0]["params"]["bands"],
        json!(6)
    );
    let fractional = refused(whole.with_value("slice_shift.bands", 6.5, &Presets::new()));
    assert!(
        fractional.contains("whole number") && fractional.contains("slice_shift.bands"),
        "{fractional}"
    );
    Ok(())
}

#[test]
fn a_value_out_of_its_range_or_not_a_number_is_refused_naming_the_address() {
    for (value, says) in [(99.0, "exposure"), (f64::NAN, "finite"), (f64::INFINITY, "finite")] {
        let said = refused(pulse().with_value("grade.exposure", value, &Presets::new()));
        assert!(
            said.contains("'grade.exposure'") && said.contains(says),
            "{value}: {said}"
        );
    }
    let opacity = refused(pulse().with_value("grade.opacity", 1.5, &Presets::new()));
    assert!(
        opacity.contains("'grade.opacity'") && opacity.contains("opacity"),
        "{opacity}"
    );
}

#[test]
fn a_drive_is_set_through_its_start_end_and_levels() -> Outcome {
    let drive = Recipe::new([Step::new("grade").param("exposure", Drive::new("depth", 0.0, 1.0))]);
    let found = addresses(&drive)?;
    for part in ["start", "end", "levels"] {
        assert!(found.contains(&format!("grade.exposure.{part}")), "{found:?}");
    }
    assert!(!found.contains(&"grade.exposure".to_owned()));
    let end = drive.with_value("grade.exposure.end", 2.0, &Presets::new())?;
    assert_eq!(json(&end)?["steps"][0]["params"]["exposure"]["end"], json!(2.0));
    let levels = drive.with_value("grade.exposure.levels", 8.0, &Presets::new())?;
    assert_eq!(json(&levels)?["steps"][0]["params"]["exposure"]["levels"], json!(8));
    assert!(refused(drive.with_value("grade.exposure.levels", 40.0, &Presets::new())).contains("levels"));
    let alone = refused(drive.with_value("grade.exposure", 1.0, &Presets::new()));
    assert!(
        alone.contains("is driven by a field: set exposure.start, exposure.end or exposure.levels"),
        "{alone}"
    );
    let undriven = refused(pulse().with_value("grade.exposure.start", 1.0, &Presets::new()));
    assert!(
        undriven.contains("is not driven by a field, so it has no 'start'"),
        "{undriven}"
    );
    Ok(())
}

#[test]
fn an_each_step_has_its_feather_opacity_seed_and_the_numbers_of_its_looks() -> Outcome {
    let recipe = Recipe::new([Entry::Each(Each::new(
        "panes",
        [Some(Step::new("grade").param("exposure", 0.1)), None],
    ))])
    .with_region("panes", bullterrier_image::region::Grid::default());
    let found = addresses(&recipe)?;
    for address in [
        "each.feather",
        "each.opacity",
        "each.seed",
        "each.looks[0].exposure",
        "each.looks[0].opacity",
    ] {
        assert!(found.contains(&address.to_owned()), "{address}: {found:?}");
    }
    assert!(
        found.iter().all(|address| !address.contains("looks[1]")),
        "a look that is none has no numbers"
    );
    let changed = recipe.with_value("each.looks[0].exposure", 0.7, &Presets::new())?;
    assert_eq!(
        json(&changed)?["steps"][0]["looks"][0]["params"]["exposure"],
        json!(0.7)
    );
    let feather = recipe.with_value("each.feather", 3.0, &Presets::new())?;
    assert_eq!(json(&feather)?["steps"][0]["feather"], json!(3.0));
    assert!(recipe.parameter("each.seed")?.whole);
    Ok(())
}

#[test]
fn the_numbers_of_a_region_and_of_the_frame_are_addressed_by_their_names() -> Outcome {
    let recipe = pulse().with_region(
        "near",
        Band {
            of: "subject".to_owned(),
            low: 0.2,
            high: 0.6,
            ..Band::default()
        },
    );
    assert_eq!(recipe.parameter("region.near.low")?.address, "region.near.low");
    let moved = recipe.with_value("region.near.low", 0.4, &Presets::new())?;
    assert_eq!(json(&moved)?["regions"]["near"]["low"], json!(0.4));
    let turned = recipe.with_value("frame.angle", 400.0, &Presets::new())?;
    assert_eq!(
        json(&turned)?["frame"]["angle"],
        json!(400.0),
        "a cyclic angle takes any value"
    );
    assert!(recipe.parameter("frame.angle")?.cyclic);
    let above = refused(recipe.with_value("region.near.low", 0.9, &Presets::new()));
    assert!(
        above.contains("'region.near.low'") && above.contains("`low`"),
        "{above}"
    );
    let tall = refused(recipe.with_value("frame.margin", 3.0, &Presets::new()));
    assert!(tall.contains("'frame.margin'") && tall.contains("margin"), "{tall}");
    Ok(())
}

#[test]
fn an_address_that_points_at_nothing_names_what_there_is_and_the_nearest() {
    let recipe = pulse().with_region(
        "near",
        Band {
            of: "subject".to_owned(),
            ..Band::default()
        },
    );
    let cases = [
        ("exposure", "not an address"),
        ("grade.exposur", "did you mean grade.exposure"),
        ("grade.nothing", "its parameters: temperature, tint, exposure"),
        ("gradee.exposure", "it has: grade, region.near, frame"),
        ("region.far.low", "the recipe's regions: near"),
        ("region.near", "addressed `region.near.number`"),
        ("frame.nothing", "'frame' has no parameter 'nothing'"),
    ];
    for (address, says) in cases {
        let said = refused(recipe.with_value(address, 0.5, &Presets::new()));
        assert!(said.starts_with(&format!("'{address}': ")), "{address}: {said}");
        assert!(said.contains(says), "{address}: expected {says:?} in {said}");
    }
}

/// The top-level numbers of the region of this kind with default values.
fn scalars(region: &Region) -> Result<Vec<String>, serde_json::Error> {
    let Value::Object(fields) = serde_json::to_value(region)? else {
        return Ok(Vec::new());
    };
    Ok(fields
        .into_iter()
        .filter(|(_, value)| value.is_number())
        .map(|(field, _)| field)
        .collect())
}

#[test]
fn every_number_of_a_region_kind_or_the_frame_has_a_row_unless_it_is_listed_as_not_a_number_to_sweep() -> Outcome {
    let all: [Region; 9] = [
        Shards::default().into(),
        Svg::default().into(),
        Subject::default().into(),
        Band::default().into(),
        Bands::default().into(),
        Components::default().into(),
        ColorRange::default().into(),
        LinearGradient::default().into(),
        RadialGradient::default().into(),
    ];
    for region in all {
        let recipe = pulse().with_region("r", region.clone());
        let have = addresses(&recipe)?;
        for field in scalars(&region)? {
            assert!(
                have.contains(&format!("region.r.{field}")),
                "{region:?}: `{field}` is a number with no row in `REGION_ROWS`"
            );
        }
    }
    let frame = serde_json::to_value(Frame::default())?;
    let have = addresses(&pulse())?;
    for (field, value) in frame.as_object().into_iter().flatten() {
        if value.is_number() {
            assert!(
                have.contains(&format!("frame.{field}")),
                "`frame.{field}` has no row in `FRAME_ROWS`"
            );
        }
    }
    Ok(())
}

#[test]
fn a_rows_range_is_the_range_the_check_holds_the_number_to() -> Outcome {
    let recipe = pulse()
        .with_region("s", Shards::default())
        .with_region("v", Svg::default())
        .with_region("c", Subject::default())
        .with_region(
            "b",
            Band {
                of: "subject".to_owned(),
                ..Band::default()
            },
        )
        .with_region(
            "n",
            Bands {
                of: "subject".to_owned(),
                ..Bands::default()
            },
        )
        .with_region(
            "w",
            Components {
                of: "subject".to_owned(),
                ..Components::default()
            },
        )
        .with_region("k", ColorRange::default())
        .with_region("g", LinearGradient::default())
        .with_region("d", RadialGradient::default());
    let presets = Presets::new();
    for number in recipe.parameters()? {
        if !(number.address.starts_with("region.") || number.address.starts_with("frame.")) || number.cyclic {
            continue;
        }
        let (Some(low), Some(high)) = (number.min, number.max) else {
            continue; // a colour has no range
        };
        for edge in [low, high] {
            let said = recipe.with_value(&number.address, edge, &presets);
            // `band.low` and `band.high` bound each other: the edge of one is refused by the other's current value
            let ordered = matches!(number.address.rsplit('.').next(), Some("low" | "high"));
            assert!(
                said.is_ok() || ordered,
                "{} at its edge {edge}: {said:?}",
                number.address
            );
        }
        let step = if number.whole { 1.0 } else { 0.001 };
        for beyond in [low - step, high + step] {
            let said = refused(recipe.with_value(&number.address, beyond, &presets));
            assert!(
                said.contains(&format!("'{}'", number.address)),
                "{} at {beyond} is accepted",
                number.address
            );
        }
    }
    Ok(())
}

#[test]
fn a_number_says_its_value_now_its_unit_and_what_it_does() -> Outcome {
    let recipe = Recipe::new([
        Step::new("grade").param("exposure", 0.3),
        Step::new("ambient_occlusion"),
        Step::new("gaussian_blur").param("radius", Drive::new("depth", 2.0, 8.0)),
    ])
    .with_region(
        "near",
        Band {
            of: "subject".to_owned(),
            low: 0.2,
            high: 0.6,
            ..Band::default()
        },
    );
    let value = |address: &str| {
        recipe.parameter(address).map(|number| match number.value {
            Some(Setting::Number(value)) => Some(value),
            _ => None,
        })
    };
    assert_eq!(value("grade.exposure")?, Some(0.3), "written");
    assert_eq!(
        value("grade.contrast")?,
        Some(1.0),
        "the default where it is not written"
    );
    assert_eq!(
        value("ambient_occlusion.opacity")?,
        Some(0.6),
        "the effect's own opacity where the step sets none"
    );
    assert_eq!(value("gaussian_blur.radius.start")?, Some(2.0));
    assert_eq!(value("gaussian_blur.radius.end")?, Some(8.0));
    assert_eq!(value("gaussian_blur.radius.levels")?, Some(5.0));
    assert_eq!(value("region.near.low")?, Some(0.2));
    assert_eq!(value("frame.angle")?, Some(0.0));
    assert_eq!(
        value("frame.aspect")?,
        None,
        "an optional number the recipe leaves unset"
    );
    let exposure = recipe.parameter("grade.exposure")?;
    assert_eq!(exposure.unit, "stops");
    assert!(
        exposure.doc.starts_with("Brightness in photographic stops"),
        "{}",
        exposure.doc
    );
    assert_eq!(recipe.parameter("region.near.low")?.unit, "fraction");
    assert_eq!(recipe.parameter("frame.angle")?.unit, "degrees");
    assert!(recipe.parameter("frame.angle")?.doc.len() > 20);
    assert_eq!(recipe.parameter("gaussian_blur.radius.levels")?.unit, "count");
    Ok(())
}

#[test]
fn an_address_is_located_in_a_step_a_region_or_the_frame_with_the_rest_of_it() -> Result<(), Error> {
    let recipe = Recipe::new([Step::new("grade"), Step::new("pixel_grid")]).with_region(
        "near",
        Band {
            of: "subject".to_owned(),
            ..Band::default()
        },
    );
    let found = recipe.locate("pixel_grid.opacity")?;
    assert_eq!((found.place, found.rest.as_str()), (Home::Step(1), "opacity"));
    let found = recipe.locate("region.near.high")?;
    assert_eq!(
        (found.place, found.rest.as_str()),
        (Home::Region("near".to_owned()), "high")
    );
    let found = recipe.locate("frame.margin")?;
    assert_eq!((found.place, found.rest.as_str()), (Home::Frame, "margin"));
    assert_eq!(found.parameter.address, "frame.margin");
    Ok(())
}

// --- one convention for directions and lengths -------------------------------------------------------------------
// A number is a direction (cyclic degrees, 0 to 360, clockwise from the right), a rotation (cyclic, -180 to 180,
// clockwise when positive), a length (px) or a share of something named. The lists below hold each number of a region
// or the frame that breaks the convention by its name, with the reason.

/// Degrees numbers that are how far something is turned although named `angle`: the reason each is a rotation.
const ROTATIONS: &[(&str, &str)] = &[("frame.angle", "how far the photo is turned before the steps")];
/// Lengths written as a share, with what the share is of.
const LENGTHS_AS_SHARES: &[(&str, &str)] = &[
    ("region.radial_gradient.radius", "the picture's shorter side"),
    ("region.band.feather", "the field's range of values"),
    (
        "region.color_range.feather",
        "the Oklab distance from black to white, beyond the tolerance",
    ),
    ("frame.margin", "the longer side of the subject's box"),
    ("frame.corner_radius", "the picture's shorter side"),
];
const ROTATION_WORDS: &[&str] = &["turn", "rotate", "rotation"];
const DIRECTION_WORDS: &[&str] = &["angle", "direction"];
const LENGTH_WORDS: &[&str] = &[
    "length",
    "width",
    "size",
    "offset",
    "height",
    "spacing",
    "radius",
    "span",
    "gap",
    "cell",
    "thickness",
    "distance",
    "reach",
    "margin",
    "feather",
    "wavelength",
    "amplitude",
];
const POSITIONS: &[&str] = &["x", "y", "at", "base"]; // a position is a fraction of each axis, not a length

/// Whether `doc` says it runs clockwise (not "counter-clockwise" or "anticlockwise").
fn says_clockwise(doc: &str) -> bool {
    let doc = doc.to_lowercase();
    doc.match_indices("clockwise").any(|(at, _)| {
        !doc[..at]
            .chars()
            .next_back()
            .is_some_and(|before| before.is_ascii_lowercase() || before == '-')
    })
}

/// What breaks the convention among `numbers`, as one line each.
fn convention_problems(numbers: &[Item]) -> Vec<String> {
    let mut problems = Vec::new();
    for number in numbers {
        let address = number.address.as_str();
        let field = address.rsplit('.').next().unwrap_or(address);
        let words: Vec<&str> = field.split('_').collect();
        if number.unit == "degrees" {
            let rotation = words.iter().any(|word| ROTATION_WORDS.contains(word))
                || ROTATIONS.iter().any(|(listed, _)| *listed == address);
            let (low, high, what) = if rotation {
                (-180.0, 180.0, "rotation")
            } else if words.iter().any(|word| DIRECTION_WORDS.contains(word)) {
                (0.0, 360.0, "direction")
            } else {
                problems.push(format!("{address} is in degrees but no direction or rotation"));
                continue;
            };
            if !number.cyclic || (number.min, number.max) != (low, high) {
                problems.push(format!(
                    "{address} is a {what}: cyclic, {low} to {high}, not {} to {}",
                    number.min, number.max
                ));
            }
            if !says_clockwise(&number.doc) {
                problems.push(format!("{address} is a {what}: its doc must say it runs clockwise"));
            }
        }
        let named: Vec<&str> = words
            .iter()
            .copied()
            .filter(|word| !["x", "y", "min", "max"].contains(word))
            .collect();
        let last = named.last().copied().unwrap_or(field);
        let length = LENGTH_WORDS.contains(&last) && !POSITIONS.contains(&field);
        if number.unit == "fraction"
            && (length || number.doc.contains("long side"))
            && !LENGTHS_AS_SHARES.iter().any(|(listed, _)| *listed == address)
        {
            problems.push(format!(
                "{address} is a length in a share: give it in px, or list it in LENGTHS_AS_SHARES"
            ));
        }
    }
    problems
}

/// A number as the convention reads it.
struct Item {
    address: String,
    unit: String,
    min: f64,
    max: f64,
    cyclic: bool,
    doc: String,
}

fn named_number(address: &str, unit: &str, min: f64, max: f64, cyclic: bool, doc: &str) -> Item {
    Item {
        address: address.to_owned(),
        unit: unit.to_owned(),
        min,
        max,
        cyclic,
        doc: doc.to_owned(),
    }
}

#[test]
fn the_convention_check_flags_what_breaks_it_and_passes_what_keeps_it() {
    let good = [
        named_number(
            "region.r.angle",
            "degrees",
            0.0,
            360.0,
            true,
            "Clockwise from pointing right.",
        ),
        named_number(
            "region.r.turn",
            "degrees",
            -180.0,
            180.0,
            true,
            "Clockwise when positive.",
        ),
        named_number("region.r.width", "px", 0.0, 100.0, false, "How wide."),
        named_number("region.r.x", "fraction", 0.0, 1.0, false, "Where across."),
    ];
    assert_eq!(convention_problems(&good), Vec::<String>::new());
    let bad = [
        (
            "a direction over -180..180",
            named_number("region.r.angle", "degrees", -180.0, 180.0, true, "Clockwise."),
        ),
        (
            "a direction that is not cyclic",
            named_number("region.r.angle", "degrees", 0.0, 360.0, false, "Clockwise."),
        ),
        (
            "a direction that runs the other way",
            named_number("region.r.angle", "degrees", 0.0, 360.0, true, "Counter-clockwise."),
        ),
        (
            "a rotation over 0..360",
            named_number("region.r.turn", "degrees", 0.0, 360.0, true, "Clockwise."),
        ),
        (
            "an unlisted degrees field",
            named_number("region.r.lean", "degrees", 0.0, 45.0, false, "How far it leans."),
        ),
        (
            "a length in a share",
            named_number("region.r.width", "fraction", 0.0, 1.0, false, "How wide."),
        ),
    ];
    for (what, number) in bad {
        assert_eq!(convention_problems(&[number]).len(), 1, "{what}");
    }
}

#[test]
fn every_direction_rotation_and_length_of_a_region_or_the_frame_keeps_the_convention() -> Outcome {
    let regions: [(&str, Region); 9] = [
        ("shards", Shards::default().into()),
        ("svg", Svg::default().into()),
        ("subject", Subject::default().into()),
        ("band", Band::default().into()),
        ("bands", Bands::default().into()),
        ("components", Components::default().into()),
        ("color_range", ColorRange::default().into()),
        ("linear_gradient", LinearGradient::default().into()),
        ("radial_gradient", RadialGradient::default().into()),
    ];
    let mut recipe = pulse();
    for (name, region) in regions {
        recipe = recipe.with_region(name, region);
    }
    let numbers: Vec<Item> = recipe
        .parameters()?
        .into_iter()
        .filter(|number| number.address.starts_with("region.") || number.address.starts_with("frame."))
        .filter_map(|number| {
            Some(Item {
                min: number.min?,
                max: number.max?,
                address: number.address,
                unit: number.unit,
                cyclic: number.cyclic,
                doc: number.doc,
            })
        })
        .collect();
    assert_eq!(convention_problems(&numbers), Vec::<String>::new());
    // the lists name only numbers that exist and are still what they are listed as
    let have: Vec<&str> = numbers.iter().map(|number| number.address.as_str()).collect();
    for (listed, _) in ROTATIONS.iter().chain(LENGTHS_AS_SHARES) {
        assert!(have.contains(listed), "{listed} is listed but is no number");
    }
    Ok(())
}

// --- `with_values`: several numbers at once, all or nothing -----------------------------------------------------------

/// Recipes that between them have every kind of address: a plain step, a named step, a driven number, an each step with
/// looks, a region and the frame, and two steps of one effect.
fn recipes() -> Result<Vec<(&'static str, Recipe)>, Error> {
    let from = |text: Value| Recipe::from_json(&text.to_string());
    Ok(vec![
        ("plain", pulse()),
        (
            "named",
            from(json!({"steps": [{"effect": "grade", "name": "pulse", "params": {"exposure": 0.3}}]}))?,
        ),
        (
            "driven",
            from(
                json!({"steps": [{"effect": "grade", "params": {"exposure": {"by": "depth", "start": 0.0, "end": 1.0}}}]}),
            )?,
        ),
        (
            "each",
            from(json!({
                "steps": [{"each": "panes", "looks": [{"effect": "grade", "params": {"exposure": 0.1}}, null], "feather": 0.5}],
                "regions": {"panes": {"kind": "grid"}},
            }))?,
        ),
        (
            "region and frame",
            from(json!({
                "steps": [{"effect": "grade", "mask": "near"}],
                "regions": {"near": {"kind": "band", "of": "subject", "low": 0.2, "high": 0.6}},
                "frame": {"angle": 30.0},
            }))?,
        ),
        (
            "two of one effect",
            from(
                json!({"steps": [{"effect": "grade", "params": {"exposure": 0.1}}, {"effect": "grade", "params": {"exposure": 0.2}}]}),
            )?,
        ),
    ])
}

/// What `recipe` renders on a small picture, as bits, so that a difference of one bit is seen.
fn bits(recipe: &Recipe) -> Result<Vec<u32>, Error> {
    let values: Vec<f32> = (0..4 * 6 * 3_u16).map(|at| f32::from(at % 7) / 7.0).collect();
    let ramp: Vec<f32> = (0..24_u16).map(|at| f32::from(at) / 24.0).collect();
    let photo = Photo::new(Picture::new(4, 6, &values)?)
        .with_map("subject", Layer::new(4, 6, ramp.clone())?)?
        .with_map("depth", Layer::new(4, 6, ramp)?)?;
    let out = photo.render(recipe, &Presets::new(), Options::default())?;
    Ok(out.into_values().into_iter().map(f32::to_bits).collect())
}

#[test]
fn setting_every_number_to_its_own_value_gives_the_same_recipe() -> Outcome {
    for (kind, recipe) in recipes()? {
        let before = recipe.parameters()?;
        let own: Vec<(&str, Setting)> = before
            .iter()
            .filter_map(|number| Some((number.address.as_str(), number.value?)))
            .collect();
        assert!(own.len() > 3, "{kind}: {own:?}");
        let same = recipe.with_values(&own, &Presets::new())?;
        assert_eq!(same.parameters()?, before, "{kind}");
        assert_eq!(bits(&same)?, bits(&recipe)?, "{kind} renders differently");
        for (address, value) in own {
            let one = recipe.with_value(address, value, &Presets::new())?;
            assert_eq!(one.parameters()?, before, "{kind}: {address}");
        }
    }
    Ok(())
}

#[test]
fn a_new_value_changes_exactly_that_number() -> Outcome {
    let rows = [
        ("plain", "grade.exposure", 0.9),
        ("plain", "grade.opacity", 0.5),
        ("named", "pulse.exposure", -0.4),
        ("named", "grade.exposure", -0.4), // the effect reaches a named step that is the only one
        ("driven", "grade.exposure.start", 0.25),
        ("driven", "grade.exposure.end", 0.75),
        ("driven", "grade.exposure.levels", 8.0),
        ("each", "each.looks[0].exposure", 0.6),
        ("each", "each.feather", 2.0),
        ("each", "each.seed", 5.0),
        ("region and frame", "region.near.low", 0.4),
        ("region and frame", "frame.angle", 400.0),
        ("two of one effect", "grade#2.exposure", 0.9),
    ];
    let all = recipes()?;
    for (kind, address, value) in rows {
        let recipe = &all.iter().find(|(name, _)| *name == kind).ok_or(kind)?.1;
        let before = recipe.parameters()?;
        let after = recipe
            .with_values(&[(address, n(value))], &Presets::new())?
            .parameters()?;
        let at = recipe.parameter(address)?.address;
        assert_eq!(before.len(), after.len(), "{kind}: {address}");
        for (was, now) in before.iter().zip(&after) {
            if was.address == at {
                assert_eq!(now.value, Some(n(value)), "{kind}: {address}");
            } else {
                assert_eq!(was, now, "{kind}: {address} changed {}", was.address);
            }
        }
    }
    Ok(())
}

#[test]
fn several_numbers_are_set_together_and_a_rule_between_them_holds_for_the_set() -> Outcome {
    let recipe = &recipes()?[4].1; // band low 0.2, high 0.6
    let presets = Presets::new();
    let moved = recipe.with_values(
        &[
            ("region.near.low", n(0.7)),
            ("region.near.high", n(0.9)),
            ("grade.exposure", n(0.5)),
        ],
        &presets,
    )?;
    let value = |address: &str| moved.parameter(address).map(|number| number.value);
    assert_eq!(
        (
            value("region.near.low")?,
            value("region.near.high")?,
            value("grade.exposure")?
        ),
        (Some(n(0.7)), Some(n(0.9)), Some(n(0.5)))
    );
    let said = refused(recipe.with_values(&[("region.near.low", n(0.5)), ("region.near.high", n(0.3))], &presets));
    assert!(
        said.contains("'region.near.low', 'region.near.high'"),
        "neither is wrong alone, the pair is: {said}"
    );
    Ok(())
}

#[test]
fn nothing_is_set_unless_every_value_is_accepted() -> Outcome {
    let recipe = pulse();
    let before = recipe.parameters()?;
    let presets = Presets::new();
    for values in [
        [("grade.exposure", n(0.5)), ("grade.contrast", n(99.0))],
        [("grade.contrast", n(99.0)), ("grade.exposure", n(0.5))],
        [("grade.exposure", n(0.5)), ("grade.nope", n(1.0))],
        [("grade.exposure", n(0.5)), ("grade.opacity", n(f64::NAN))],
    ] {
        let said = refused(recipe.with_values(&values, &presets));
        assert!(!said.is_empty(), "{values:?} was accepted");
        assert!(!said.contains("grade.exposure"), "a good value is blamed: {said}");
    }
    assert_eq!(recipe.parameters()?, before, "the recipe itself is left as it is");
    Ok(())
}

#[test]
fn a_value_out_of_its_range_is_refused_naming_the_address_the_range_and_the_value_never_clamped() -> Outcome {
    let contrast = pulse().parameter("grade.contrast")?;
    let presets = Presets::new();
    let (Some(high), Some(low)) = (contrast.max, contrast.min) else {
        return Err("a number has a range".into());
    };
    for beyond in [high + 1.0, low - 1.0] {
        let said = refused(pulse().with_values(&[("grade.contrast", n(beyond))], &presets));
        assert!(
            said.contains("'grade.contrast'") && said.contains("`contrast`") && said.contains(&format!("{beyond}")),
            "{said}"
        );
        assert!(
            said.contains(&format!("{high}")) || said.contains(&format!("{low}")),
            "the range is named: {said}"
        );
    }
    Ok(())
}

#[test]
fn a_whole_number_takes_a_whole_value_written_as_a_float_and_refuses_a_fraction() -> Outcome {
    let recipe = Recipe::new([Step::new("slice_shift")]);
    let presets = Presets::new();
    let set = recipe.with_values(&[("slice_shift.bands", n(3.0))], &presets)?;
    assert_eq!(set.parameter("slice_shift.bands")?.value, Some(n(3.0)));
    let said = refused(recipe.with_values(&[("slice_shift.bands", n(3.5))], &presets));
    assert!(
        said.contains("'slice_shift.bands'") && said.contains("whole number") && said.contains("3.5"),
        "{said}"
    );
    Ok(())
}

#[test]
fn a_cyclic_angle_takes_any_value_and_two_addresses_of_one_number_are_refused() -> Outcome {
    let presets = Presets::new();
    let turned = pulse().with_values(&[("frame.angle", n(-725.0))], &presets)?;
    assert_eq!(turned.parameter("frame.angle")?.value, Some(n(-725.0)));
    let named = Recipe::from_json(&json!({"steps": [{"effect": "grade", "name": "pulse"}]}).to_string())?;
    let said = refused(named.with_values(&[("pulse.exposure", n(0.1)), ("grade.exposure", n(0.2))], &presets));
    assert!(
        said.contains("'pulse.exposure' and 'grade.exposure'") && said.contains("same number"),
        "{said}"
    );
    Ok(())
}

#[test]
fn an_unknown_address_among_good_ones_lists_what_is_valid_and_the_nearest() {
    let said = refused(pulse().with_values(
        &[("grade.exposure", n(0.5)), ("grade.exposur", n(0.1))],
        &Presets::new(),
    ));
    assert!(
        said.contains("'grade.exposur'")
            && said.contains("its parameters:")
            && said.contains("did you mean grade.exposure"),
        "{said}"
    );
}

// --- colours ----------------------------------------------------------------------------------------------------------

#[test]
fn a_seed_set_by_a_number_is_rounded_to_the_nearest_whole_seed_and_other_whole_numbers_stay_strict() -> Outcome {
    let recipe = Recipe::new([Step::new("grain")]);
    let presets = Presets::new();
    let render =
        |value: f64| -> Result<Vec<u32>, Error> { bits(&recipe.with_values(&[("grain.seed", n(value))], &presets)?) };
    assert_eq!(render(3.4)?, render(3.0)?, "3.4 is seed 3");
    assert_eq!(render(2.6)?, render(3.0)?, "2.6 is seed 3");
    assert_eq!(render(3.5)?, render(4.0)?, "a half goes away from zero");
    assert_ne!(render(3.0)?, render(4.0)?, "another seed is another picture");
    let held = recipe.with_values(&[("grain.seed", n(3.4))], &presets)?;
    assert_eq!(
        held.parameter("grain.seed")?.value,
        Some(n(3.0)),
        "the recipe holds the whole seed"
    );
    let said = refused(recipe.with_values(&[("grain.seed", n(-0.6))], &presets));
    assert!(
        said.contains("'grain.seed'") && said.contains('1'),
        "-0.6 is seed -1, below 0: {said}"
    );
    let fraction =
        refused(Recipe::new([Step::new("slice_shift")]).with_values(&[("slice_shift.bands", n(3.4))], &presets));
    assert!(fraction.contains("whole number"), "only a seed rounds: {fraction}");
    Ok(())
}

#[test]
fn an_each_steps_seed_rounds_like_any_seed() -> Outcome {
    let recipe = Recipe::from_json(
        &json!({"steps": [{"each": "panes", "looks": [null]}], "regions": {"panes": {"kind": "grid"}}}).to_string(),
    )?;
    let set = recipe.with_values(&[("each.seed", n(7.4))], &Presets::new())?;
    assert_eq!(set.parameter("each.seed")?.value, Some(n(7.0)));
    Ok(())
}

fn ramp() -> Result<Recipe, Error> {
    Recipe::from_json(
        &json!({"steps": [{"effect": "gradient_map", "params": {"stops": ["#000000", "#808080", "#ffffff"]}}]})
            .to_string(),
    )
}

#[test]
fn each_entry_of_a_palette_is_a_colour_parameter_listed_in_order() -> Outcome {
    let recipe = ramp()?;
    let found = addresses(&recipe)?;
    let at = |address: &str| found.iter().position(|found| found == address);
    assert_eq!(
        at("gradient_map.stops[1]"),
        at("gradient_map.stops[0]").map(|at| at + 1),
        "{found:?}"
    );
    assert!(
        at("gradient_map.stops[2]").is_some() && at("gradient_map.stops[3]").is_none(),
        "{found:?}"
    );
    let middle = recipe.parameter("gradient_map.stops[1]")?;
    assert_eq!(middle.kind, ParameterKind::Color);
    assert_eq!(
        middle.value,
        Some(Setting::Color(Color::parse(&json!("#808080")).ok_or("colour")?))
    );
    assert!(
        !middle.nullable && middle.doc.contains("gradient's colours"),
        "{middle:?}"
    );
    let default = Recipe::new([Step::new("gradient_map")]);
    assert_eq!(
        default.parameter("gradient_map.stops[1]")?.value,
        Some(Setting::Color(Color([1.0, 1.0, 1.0]))),
        "an unwritten palette lists its default entries"
    );
    Ok(())
}

#[test]
fn one_palette_entry_set_by_value_changes_only_that_entry() -> Outcome {
    let recipe = ramp()?;
    let presets = Presets::new();
    let red = Setting::read("gradient_map.stops[1]", &json!("#ff0000"))?;
    let set = recipe.with_value("gradient_map.stops[1]", red, &presets)?;
    assert_eq!(
        json(&set)?["steps"][0]["params"]["stops"],
        json!(["#000000", "#ff0000", "#ffffff"])
    );
    assert_eq!(
        set.parameter("gradient_map.stops[0]")?.value,
        recipe.parameter("gradient_map.stops[0]")?.value
    );
    assert_ne!(bits(&set)?, bits(&recipe)?, "the picture follows the entry");
    // a palette left at its default is written whole, with the one entry changed
    let default = Recipe::new([Step::new("gradient_map")]).with_value("gradient_map.stops[1]", red, &presets)?;
    assert_eq!(
        json(&default)?["steps"][0]["params"]["stops"],
        json!(["#000000", "#ff0000"])
    );
    Ok(())
}

#[test]
fn a_palette_entry_in_an_each_looks_is_addressed_by_its_index_and_a_missing_entry_is_refused() -> Outcome {
    let recipe = Recipe::from_json(
        &json!({
            "steps": [{"each": "panes", "looks": [{"effect": "halftone"}, null]}],
            "regions": {"panes": {"kind": "grid"}},
        })
        .to_string(),
    )?;
    let presets = Presets::new();
    let blue = Setting::read("each.looks[0].inks[0]", &json!("#0000ff"))?;
    let set = recipe.with_value("each.looks[0].inks[0]", blue, &presets)?;
    assert_eq!(set.parameter("each.looks[0].inks[0]")?.value, Some(blue));
    let said = refused(ramp()?.with_value("gradient_map.stops[3]", blue, &presets));
    assert!(
        said.contains("'gradient_map.stops[3]'") && said.contains("stops[2]"),
        "{said}"
    );
    let number = refused(ramp()?.with_value("gradient_map.stops[1]", n(0.5), &presets));
    assert!(number.contains("colour"), "{number}");
    Ok(())
}

fn lamp() -> Recipe {
    Recipe::new([Step::new("point_light").param("gain", 1.0), Step::new("bloom")])
}

fn colour(spelling: &Value) -> Result<Setting, Error> {
    Setting::read("point_light.color", spelling)
}

#[test]
fn a_colour_is_listed_with_its_kind_value_and_no_range_and_the_numbers_stay_as_they_were() -> Outcome {
    let recipe = lamp();
    let found = recipe.parameter("point_light.color")?;
    assert_eq!(found.kind, ParameterKind::Color);
    assert_eq!(
        found.value,
        Some(Setting::Color(Color([1.0, 1.0, 1.0]))),
        "the effect's default"
    );
    assert_eq!(
        (found.min, found.max, found.unit.as_str(), found.whole, found.cyclic),
        (None, None, "", false, false)
    );
    assert!(
        !found.nullable && found.doc.contains("colour of the light"),
        "{found:?}"
    );
    let optional = recipe.parameter("bloom.color")?;
    assert!(optional.nullable && optional.value.is_none(), "{optional:?}");
    let gain = recipe.parameter("point_light.gain")?;
    assert_eq!((gain.kind, gain.value), (ParameterKind::Number, Some(n(1.0))));
    assert!(gain.min.is_some() && !gain.nullable);
    assert_eq!(
        addresses(&recipe)?
            .iter()
            .position(|address| address == "point_light.color"),
        addresses(&recipe)?
            .iter()
            .position(|address| address == "point_light.y")
            .map(|at| at + 1),
        "in the order the effect declares them"
    );
    Ok(())
}

#[test]
fn the_spellings_of_a_colour_agree_and_set_the_same_recipe() -> Outcome {
    let spellings = [
        json!("#ff8800"),
        json!("#f80"),
        json!([1.0, 136.0 / 255.0, 0.0]),
        json!(" #FF8800 "),
    ];
    let presets = Presets::new();
    let set: Vec<Recipe> = spellings
        .into_iter()
        .map(|spelling| lamp().with_value("point_light.color", colour(&spelling)?, &presets))
        .collect::<Result<_, Error>>()?;
    for other in &set[1..] {
        assert_eq!(json(other)?, json(&set[0])?);
        assert_eq!(other.parameters()?, set[0].parameters()?);
    }
    assert_eq!(
        json(&set[0])?["steps"][0]["params"]["color"],
        json!("#ff8800"),
        "written as hex"
    );
    Ok(())
}

#[test]
fn a_colour_set_by_address_changes_the_render_and_only_that() -> Outcome {
    let presets = Presets::new();
    let warm = lamp().with_value("point_light.color", colour(&json!("#ff8800"))?, &presets)?;
    assert_ne!(bits(&warm)?, bits(&lamp())?, "the lamp's colour shows");
    let same = lamp().with_value("point_light.color", colour(&json!("#ffffff"))?, &presets)?;
    assert_eq!(bits(&same)?, bits(&lamp())?, "its own value changes nothing");
    let before = lamp().parameters()?;
    for (was, now) in before.iter().zip(&warm.parameters()?) {
        if was.address != "point_light.color" {
            assert_eq!(was, now, "{} changed", was.address);
        }
    }
    Ok(())
}

#[test]
fn a_channel_that_is_no_whole_255th_is_written_as_a_list_and_reads_back_the_same() -> Outcome {
    let set = lamp().with_value("point_light.color", colour(&json!([0.1, 0.25, 0.5]))?, &Presets::new())?;
    assert_eq!(json(&set)?["steps"][0]["params"]["color"], json!([0.1, 0.25, 0.5]));
    let back = Recipe::from_json(&json(&set)?.to_string())?;
    assert_eq!(
        back.parameter("point_light.color")?.value,
        set.parameter("point_light.color")?.value
    );
    Ok(())
}

#[test]
fn an_optional_colour_is_set_and_then_has_a_value() -> Outcome {
    let set = lamp().with_value("bloom.color", colour(&json!("#00ff00"))?, &Presets::new())?;
    assert_eq!(
        set.parameter("bloom.color")?.value,
        Some(Setting::Color(Color([0.0, 1.0, 0.0])))
    );
    Ok(())
}

#[test]
fn setting_every_parameter_to_its_own_value_changes_nothing_colours_included() -> Outcome {
    let before = lamp().parameters()?;
    let own: Vec<(&str, Setting)> = before
        .iter()
        .filter_map(|parameter| Some((parameter.address.as_str(), parameter.value?)))
        .collect();
    assert!(own.iter().any(|(_, value)| matches!(value, Setting::Color(_))));
    let same = lamp().with_values(&own, &Presets::new())?;
    assert_eq!(same.parameters()?, before);
    assert_eq!(bits(&same)?, bits(&lamp())?);
    Ok(())
}

#[test]
fn a_bad_colour_or_the_wrong_kind_of_setting_is_refused_naming_the_address_and_the_fix() {
    for bad in [
        json!("#12"),
        json!("red"),
        json!([1.0, 0.5]),
        json!([1.0, 0.5, 2.0]),
        json!("#gg0000"),
    ] {
        let said = colour(&bad).err().map(|error| error.to_string()).unwrap_or_default();
        assert!(
            said.starts_with("'point_light.color': ") && said.contains("'#rrggbb', '#rgb' or [r, g, b]"),
            "{bad}: {said}"
        );
    }
    let said = Setting::read("point_light.color", &json!(true))
        .err()
        .map(|error| error.to_string());
    assert!(said.is_some_and(|said| said.contains("neither a number nor a colour")));
    let presets = Presets::new();
    let number_for_colour = refused(lamp().with_value("point_light.color", 0.5, &presets));
    assert!(
        number_for_colour.starts_with("'point_light.color': ") && number_for_colour.contains("is a colour"),
        "{number_for_colour}"
    );
    let colour_for_number = refused(lamp().with_value("point_light.gain", Color([1.0, 0.0, 0.0]), &presets));
    assert!(
        colour_for_number.starts_with("'point_light.gain': ") && colour_for_number.contains("is a number"),
        "{colour_for_number}"
    );
}

#[test]
fn an_unknown_colour_address_names_the_nearest_parameters() {
    let said = refused(lamp().with_value("point_light.colour", Color([1.0, 0.0, 0.0]), &Presets::new()));
    assert!(
        said.starts_with("'point_light.colour': ") && said.contains("did you mean point_light.color"),
        "{said}"
    );
}
