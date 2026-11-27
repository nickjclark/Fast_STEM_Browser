//! A metadata tree: nested names and values, as HyperSpy stores them.

use std::collections::BTreeMap;

use serde_json::{Value, json};

pub type MetaMap = BTreeMap<String, Meta>;

#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Strs(Vec<String>),
    /// A list of mixed items.
    List(Vec<Meta>),
    Map(MetaMap),
}

impl Default for Meta {
    fn default() -> Self {
        Meta::Map(MetaMap::new())
    }
}

impl Meta {
    pub fn map() -> Self {
        Self::default()
    }

    pub fn from_json(v: &Value) -> Self {
        match v {
            Value::Null => Meta::None,
            Value::Bool(b) => Meta::Bool(*b),
            Value::Number(n) => match n.as_i64() {
                Some(i) => Meta::Int(i),
                None => Meta::Float(n.as_f64().unwrap_or(f64::NAN)),
            },
            Value::String(s) => Meta::Str(s.clone()),
            Value::Object(o) => Meta::Map(o.iter().map(|(k, v)| (k.clone(), Meta::from_json(v))).collect()),
            Value::Array(a) => {
                if !a.is_empty() && a.iter().all(Value::is_i64) {
                    Meta::Ints(a.iter().filter_map(Value::as_i64).collect())
                } else if !a.is_empty() && a.iter().all(Value::is_number) {
                    Meta::Floats(a.iter().filter_map(Value::as_f64).collect())
                } else if !a.is_empty() && a.iter().all(Value::is_string) {
                    Meta::Strs(a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                } else {
                    Meta::List(a.iter().map(Meta::from_json).collect())
                }
            }
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            Meta::None => Value::Null,
            Meta::Bool(b) => json!(b),
            Meta::Int(i) => json!(i),
            Meta::Float(f) => json!(f),
            Meta::Str(s) => json!(s),
            Meta::Ints(v) => json!(v),
            Meta::Floats(v) => json!(v),
            Meta::Strs(v) => json!(v),
            Meta::List(v) => Value::Array(v.iter().map(Meta::to_json).collect()),
            Meta::Map(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), v.to_json())).collect()),
        }
    }

    /// Set a value at a dotted path such as `"General.title"`, creating groups on the way.
    pub fn set(&mut self, path: &str, value: Meta) {
        let mut node = self;
        let mut parts = path.split('.').peekable();
        while let Some(p) = parts.next() {
            if !matches!(node, Meta::Map(_)) {
                *node = Meta::map();
            }
            let Meta::Map(m) = node else { unreachable!() };
            if parts.peek().is_none() {
                m.insert(p.to_string(), value);
                return;
            }
            node = m.entry(p.to_string()).or_default();
        }
    }

    /// Copy `other` over this tree, keeping groups and values `other` doesn't mention.
    pub fn merge(&mut self, other: &Meta) {
        match (self, other) {
            (Meta::Map(a), Meta::Map(b)) => {
                for (k, v) in b {
                    match a.get_mut(k) {
                        Some(x) => x.merge(v),
                        None => {
                            a.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            (a, b) => *a = b.clone(),
        }
    }
}
