//! The viewer's layer stack, as stored in a saved file.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::SaveError;

/// The format of a stored layer stack. Version 1, which had no number, stored settings by
/// position; from version 2 they are stored by name.
pub const RECIPE_VERSION: u64 = 2;

/// One setting of a layer. Matches the viewer's setting values.
#[derive(Clone, Debug, PartialEq)]
pub enum RecipeValue {
    Num(f64),
    Choice(usize),
    Weights(Vec<f64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecipeLayer {
    /// The filter's stable identifier.
    pub filter: String,
    pub on: bool,
    /// The settings, by name, so that a filter's settings can be reordered safely.
    pub settings: BTreeMap<String, RecipeValue>,
    /// What it worked with that isn't a setting (Noise2Void's model), for whoever reads the file.
    pub about: Option<String>,
    /// Which model it used (name, number, file), for a filter that has one.
    pub model: Option<Value>,
}

/// An ordered list of layers. Index 0 is applied first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Recipe {
    pub layers: Vec<RecipeLayer>,
}

// JSON has no NaN or infinity, so those are stored as text.
fn num_json(v: f64) -> Value {
    if v.is_finite() { json!(v) } else { json!(v.to_string()) }
}

fn num_from(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.parse().ok())
}

impl Recipe {
    pub fn to_json(&self) -> Value {
        let layers: Vec<Value> = self.layers.iter().map(|l| {
            let settings: Map<String, Value> = l.settings.iter().map(|(k, p)| (k.clone(), match p {
                RecipeValue::Num(v) => json!({"num": num_json(*v)}),
                RecipeValue::Choice(v) => json!({"choice": v}),
                RecipeValue::Weights(w) => json!({"weights": w.iter().map(|x| num_json(*x)).collect::<Vec<_>>()}),
            })).collect();
            let mut v = json!({"filter": l.filter, "on": l.on, "settings": settings});
            if let Some(a) = &l.about {
                v["about"] = json!(a);
            }
            if let Some(m) = &l.model {
                v["model"] = m.clone();
            }
            v
        }).collect();
        json!({"recipe_version": RECIPE_VERSION, "layers": layers})
    }

    pub fn from_json(v: &Value) -> Result<Self, SaveError> {
        let bad = || SaveError::Invalid("The filters stored in this file are not readable".into());
        match v.get("recipe_version").map(Value::as_u64) {
            None => return Err(SaveError::Invalid("The filters in this file are in an older format".into())),
            Some(Some(RECIPE_VERSION)) => {}
            Some(Some(n)) if n > RECIPE_VERSION => return Err(SaveError::Invalid(format!("The filters in this file are in a newer format (version {n}, this viewer reads {RECIPE_VERSION})"))),
            Some(_) => return Err(bad()),
        }
        let mut layers = Vec::new();
        for l in v.get("layers").and_then(Value::as_array).ok_or_else(bad)? {
            let mut settings = BTreeMap::new();
            for (k, p) in l.get("settings").and_then(Value::as_object).ok_or_else(bad)? {
                let value = if let Some(n) = p.get("num") {
                    RecipeValue::Num(num_from(n).ok_or_else(bad)?)
                } else if let Some(c) = p.get("choice") {
                    RecipeValue::Choice(c.as_u64().ok_or_else(bad)? as usize)
                } else if let Some(w) = p.get("weights") {
                    let w = w.as_array().ok_or_else(bad)?;
                    RecipeValue::Weights(w.iter().map(num_from).collect::<Option<Vec<_>>>().ok_or_else(bad)?)
                } else {
                    return Err(bad());
                };
                settings.insert(k.clone(), value);
            }
            layers.push(RecipeLayer {
                filter: l.get("filter").and_then(Value::as_str).ok_or_else(bad)?.to_string(),
                on: l.get("on").and_then(Value::as_bool).ok_or_else(bad)?,
                settings,
                about: l.get("about").and_then(Value::as_str).map(str::to_string),
                model: l.get("model").filter(|m| m.is_object()).cloned(),
            });
        }
        Ok(Recipe { layers })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Recipe {
        let settings = BTreeMap::from([
            ("radius".to_string(), RecipeValue::Num(1.5)),
            ("mode".to_string(), RecipeValue::Choice(2)),
            ("weights".to_string(), RecipeValue::Weights(vec![0.5, f64::INFINITY])),
        ]);
        Recipe { layers: vec![RecipeLayer { filter: "demo".into(), on: true, settings, about: None, model: None }] }
    }

    #[test]
    fn settings_come_back_by_name_in_any_stored_order() {
        let r = sample();
        assert_eq!(Recipe::from_json(&r.to_json()).unwrap(), r);
        let shuffled = json!({"recipe_version": RECIPE_VERSION, "layers": [{"filter": "demo", "on": true, "settings": {
            "weights": {"weights": [0.5, "inf"]}, "mode": {"choice": 2}, "radius": {"num": 1.5}}}]});
        assert_eq!(Recipe::from_json(&shuffled).unwrap(), r);
    }

    #[test]
    fn a_stack_stored_by_position_is_refused_rather_than_guessed() {
        let old = json!({"layers": [{"filter": "demo", "on": true, "params": [{"num": 1.5}]}]});
        assert!(Recipe::from_json(&old).unwrap_err().to_string().contains("older format"));
            // A newer format is refused.
        {
            let new = json!({"recipe_version": RECIPE_VERSION + 1, "layers": []});
            assert!(Recipe::from_json(&new).unwrap_err().to_string().contains("newer format"));
    
        }
    }

    #[test]
    fn a_layer_s_model_is_kept_beside_its_settings() {
        let mut r = sample();
        r.layers[0].about = Some("model run 3, 4000 steps".into());
        let j = r.to_json();
        assert_eq!(j["layers"][0]["about"], "model run 3, 4000 steps");
        assert_eq!(Recipe::from_json(&j).unwrap(), r);
        assert!(sample().to_json()["layers"][0].get("about").is_none());
        r.layers[0].model = Some(json!({"name": "run 3", "id": 7, "path": "a/run3.safetensors"}));
        let j = r.to_json();
        assert_eq!(j["layers"][0]["model"]["path"], "a/run3.safetensors");
        assert_eq!(Recipe::from_json(&j).unwrap(), r);
        assert!(sample().to_json()["layers"][0].get("model").is_none());
    }

}
