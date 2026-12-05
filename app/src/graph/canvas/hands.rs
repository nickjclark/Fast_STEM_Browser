//! What a drag is aiming at, and what letting go of it does.

use super::*;

/// Whether a box with no wires can go in a wire that carries `kind`: it has a main input and a
/// first output of that kind.
pub(super) fn goes_in_wire(graph: &Graph, id: BoxId, kind: DataKind) -> bool {
    let Some(node) = graph.node(id) else { return false };
    let What::Box(def) = &node.what else { return false };
    if graph.wires().iter().any(|w| w.from.node == id || w.to.node == id) {
        return false;
    }
    let inputs = def.inputs();
    let Some(main) = def.follows().and_then(|f| inputs.get(f)) else { return false };
    main.kind == kind && def.outputs(&node.v, &vec![Vec::new(); inputs.len()]).first().is_some_and(|o| o.kind == kind)
}

/// What a click on a box says: Ctrl picks it to show beside the one selected, Shift adds it to the
/// boxes selected.
pub(super) fn clicked_box(keys: egui::Modifiers, id: BoxId) -> CanvasEvent {
    if keys.command {
        CanvasEvent::SecondBox(id)
    } else if keys.shift {
        CanvasEvent::AddBox(id)
    } else {
        CanvasEvent::Box(id)
    }
}

pub(super) fn wire_views(placed: &[Placed], input: &CanvasInput) -> Vec<WireView> {
    let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);
    let mut seen: HashMap<InRef, usize> = HashMap::new();
    let mut views = Vec::new();
    for w in input.graph.wires() {
        let place = {
            let n = seen.entry(w.to).or_default();
            *n += 1;
            *n - 1
        };
        let (Some(from), Some(to)) = (at(w.from.node), at(w.to.node)) else { continue };
        let Some(row) = to.row_of(w.to, place) else { continue };
        let (a, made) = from.leaves_at(&w.from);
        let kind = from.outputs.iter().find(|o| o.0 == w.from).map_or(to.inputs[to.slots[row].def].kind, |o| o.2.kind());
        views.push(WireView { from: w.from.clone(), to: w.to, place, a, b: to.input_at(row), kind, dead: !made });
    }
    views
}

/// What a wire in hand is over at `p`: the topmost box there, and whether the wire would go in.
pub(super) fn aim_at(hand: &Hand, placed: &[Placed], order: &[BoxId], graph: &Graph, p: Pos2) -> Option<Aim> {
    for id in order.iter().rev() {
        let Some(b) = placed.iter().find(|b| b.node.id == *id) else { continue };
        if !b.rect.expand(AIM).contains(p) {
            continue;
        }
        let over = b.over(p);
        let verdict = match (hand, over) {
            (Hand::FromOut { from, kind } | Hand::Held { from, kind, .. }, Some(Over::In(row))) => {
                let to = b.in_ref(row);
                Some(match hand {
                    Hand::Held { was, .. } if *was == to => Ok(()),
                    _ => graph.can_connect(from, *kind, to),
                })
            }
            (Hand::FromIn { to }, Some(Over::Out(row))) => {
                let out = b.outputs[row];
                Some(graph.can_connect(&out.0, out.2.kind(), *to))
            }
            _ => None,
        };
        return Some(Aim { node: *id, over, verdict });
    }
    None
}

/// What letting go of a wire does. A wire picked up and let go over empty canvas inside the canvas
/// is cut; one let go on a box but not on a port, or on an input it cannot go into, does nothing.
pub(super) fn let_go(hand: &Hand, aim: Option<&Aim>, placed: &[Placed], inside: bool, graph: &Graph) -> Option<CanvasEvent> {
    let b = aim.and_then(|a| placed.iter().find(|b| b.node.id == a.node));
    let over = aim.and_then(|a| a.over);
    let fits = aim.is_some_and(|a| matches!(a.verdict, Some(Ok(()))));
    match (hand, b, over) {
        (Hand::FromOut { from, kind }, Some(b), Some(Over::In(row))) if fits => Some(CanvasEvent::Connect { from: from.clone(), kind: *kind, to: b.in_ref(row), was: None }),
        (Hand::FromIn { to }, Some(b), Some(Over::Out(row))) if fits => {
            let out = b.outputs[row];
            Some(CanvasEvent::Connect { from: out.0.clone(), kind: out.2.kind(), to: *to, was: None })
        }
        (Hand::Held { from, kind, was, place }, Some(b), Some(Over::In(row))) if fits => {
            let to = b.in_ref(row);
            if to == *was {
                // Among the dots of its own input: it moves to the one it is let go on.
                let slot = &b.slots[row];
                let new = slot.place.min(graph.wires_into(to).len().saturating_sub(1));
                (b.inputs[slot.def].many && new != *place).then_some(CanvasEvent::Reorder(to, *place, new))
            } else {
                Some(CanvasEvent::Connect { from: from.clone(), kind: *kind, to, was: Some((*was, *place)) })
            }
        }
        (Hand::Held { was, place, .. }, None, _) if inside => Some(CanvasEvent::Disconnect(*was, *place)),
        _ => None,
    }
}
