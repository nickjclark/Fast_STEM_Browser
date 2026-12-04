use super::sample::{Sample, sample};
use super::*;

#[test]
fn a_boxes_size_is_its_title_or_its_rows_and_picture() {
    assert_eq!(box_size(0, 3, 2), [BOX_W, TITLE_H]);
    // The rows are as many as the inputs or the outputs, whichever are more.
    let (two, five) = (box_size(1, 2, 1), box_size(1, 2, 5));
    assert_eq!(two[1] - TITLE_H - 6.0 - PICTURE_H - 6.0, 2.0 * ROW_H);
    assert_eq!(five[1] - two[1], 3.0 * ROW_H);
    assert_eq!(box_size(1, 0, 0)[1], TITLE_H + 6.0 + PICTURE_H + 6.0);
}

#[test]
fn a_dot_is_on_its_boxs_edge_in_its_row_or_on_its_title() {
    let pos = [100.0, 50.0];
    assert_eq!(port_at(pos, 1, 0, false), pos2(100.0, 50.0 + TITLE_H + ROW_H * 0.5));
    assert_eq!(port_at(pos, 1, 2, true), pos2(100.0 + BOX_W, 50.0 + TITLE_H + ROW_H * 2.5));
    // With its title only, every dot is on the title.
    assert_eq!(port_at(pos, 0, 3, true), pos2(100.0 + BOX_W, 50.0 + TITLE_H * 0.5));
    assert_eq!(port_at(pos, 0, 0, false), pos2(100.0, 50.0 + TITLE_H * 0.5));
}

#[test]
fn a_point_on_a_wire_is_no_distance_from_it_and_one_off_it_is_how_far() {
    let (a, b) = (pos2(0.0, 0.0), pos2(300.0, 100.0));
    let c = curve(a, b);
    let mid = curve_at(&c, 0.5);
    assert!(distance_to_wire(a, b, mid) < 0.01);
    assert!(distance_to_wire(a, b, a) < 0.01 && distance_to_wire(a, b, b) < 0.01);
    // The curve is level where it leaves, so a point straight above the start is as far as it is high.
    let d = distance_to_wire(a, b, pos2(0.0, -30.0));
    assert!((d - 30.0).abs() < 1.5, "{d}");
    assert!(distance_to_wire(a, b, pos2(150.0, 50.0 + 3.0)) < NEAR, "close to the middle");
    assert!(distance_to_wire(a, b, pos2(150.0, 200.0)) > NEAR * 5.0);
}

#[test]
fn fitting_shows_everything_at_most_whole_size() {
    let view = Rect::from_min_size(pos2(10.0, 20.0), vec2(400.0, 300.0));
    // Too big to fit: smaller. Every corner is inside the view.
    let all = Rect::from_min_size(pos2(0.0, 0.0), vec2(2000.0, 600.0));
    let t = fit_to(all, view);
    assert!(t.scaling < 1.0 && t.scaling >= 0.1);
    for corner in [all.left_top(), all.right_bottom()] {
        assert!(view.contains(t * corner), "{corner:?}");
    }
    // Small: not made larger than it is, and in the middle.
    let small = Rect::from_min_size(pos2(0.0, 0.0), vec2(100.0, 50.0));
    let t = fit_to(small, view);
    assert_eq!(t.scaling, 1.0);
    assert!((t * small.center() - view.center()).length() < 0.01);
    // Very large: no smaller than a tenth.
    assert_eq!(fit_to(Rect::from_min_size(pos2(0.0, 0.0), vec2(50000.0, 50000.0)), view).scaling, 0.1);
}

#[test]
fn a_long_name_loses_its_middle() {
    assert_eq!(short_name("HAADF_0306.dm4"), "HAADF_0306.dm4");
    let long = "STEM HAADF 18.5 Mx 1323 crop512.emd";
    let s = short_name(long);
    assert_eq!(s.chars().count(), NAME_MAX - 1);
    assert!(s.starts_with("STEM HAADF") && s.ends_with("512.emd") && s.contains('…'));
}

#[test]
fn the_view_of_a_file_goes_with_its_filters_to_the_next_only_once_fitted() {
    let mut c = Canvas::default();
    c.views.insert(1, View { to_global: TSTransform { scaling: 0.5, translation: vec2(3.0, 4.0) }, heights: HashMap::new(), applied: HashMap::new(), fit_wanted: 0, order: vec![BoxId(7)] });
    c.carry_view(1, 2);
    assert_eq!(c.views[&2].to_global.scaling, 0.5);
    assert_eq!(c.views[&2].fit_wanted, 0);
    // A view still being fitted is not carried: the next file is fitted for itself.
    c.views.insert(3, View::default());
    c.carry_view(3, 4);
    assert!(!c.views.contains_key(&4));
}

#[test]
fn boxes_are_laid_out_again_only_when_what_they_were_laid_out_for_changes() {
    let mut c = Canvas::default();
    assert!(c.laid_for(1, (5, 2, 3)));
    assert!(!c.laid_for(1, (5, 2, 3)));
    assert!(c.laid_for(1, (6, 2, 3)));
    assert!(c.laid_for(2, (6, 2, 3)));
}

/// The sample drawn in a window, a frame at a time.
struct Window {
    ctx: egui::Context,
    canvas: Canvas,
    sample: Sample,
    errors: HashMap<u64, String>,
    looks: HashMap<BoxId, BoxLook>,
}

const SCREEN: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(900.0, 600.0));

impl Window {
    fn new() -> Window {
        let mut w = Window { ctx: egui::Context::default(), canvas: Canvas::default(), sample: sample(), errors: HashMap::new(), looks: HashMap::new() };
        // The first frames fit everything in view.
        for _ in 0..4 {
            w.frame(vec![]);
        }
        w
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> Vec<CanvasEvent> {
        let (canvas, sample, ctx) = (&mut self.canvas, &self.sample, &self.ctx);
        let summary = |_: BoxId| String::new();
        let input = CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &[], also: &[], second: None, more: &[], shown: None, errors: &self.errors, summary: &summary, looks: &self.looks, map: Colormap::GREY, window: None };
        let mut done = Vec::new();
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| {
            done = canvas.show(ui, &input, SCREEN).events;
        });
        out.textures_delta.clear();
        done
    }

    /// Where a point of the canvas is on the screen now.
    fn at(&self, q: Pos2) -> Pos2 {
        self.canvas.views[&1].to_global * q
    }

    fn input(&self) -> CanvasInput<'_> {
        CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &self.sample.graph, shapes: &self.sample.shapes, selected: &[], also: &[], second: None, more: &[], shown: None, errors: &self.errors, summary: &|_| String::new(), looks: &self.looks, map: Colormap::GREY, window: None }
    }

    fn rect_of(&self, id: BoxId) -> Rect {
        self.canvas.place(&self.input()).iter().find(|b| b.node.id == id).unwrap().rect
    }

    /// A press and release at `q` (canvas coordinates): what the release did.
    fn click(&mut self, q: Pos2) -> Vec<CanvasEvent> {
        let at = self.at(q);
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        self.frame(vec![egui::Event::PointerMoved(at)]);
        self.frame(vec![button(true)]);
        let done = self.frame(vec![button(false)]);
        self.frame(vec![]);
        done
    }
}

#[test]
fn every_box_is_drawn_in_view_once_fitted() {
    let w = Window::new();
    let s = &w.sample;
    let view = Rect::from_min_max(pos2(0.0, STRIP_H), SCREEN.max);
    for id in [s.file, s.gaussian, s.median, s.wiener] {
        let r = w.rect_of(id);
        assert!(view.contains(w.at(r.left_top())) && view.contains(w.at(r.right_bottom())), "a box is out of view");
    }
    assert!(w.canvas.views[&1].to_global.scaling <= 1.0);
}

#[test]
fn a_click_on_a_box_is_that_box_and_on_an_outputs_name_that_output() {
    let mut w = Window::new();
    let g = w.rect_of(w.sample.gaussian);
    assert_eq!(w.click(g.center()), vec![CanvasEvent::Box(w.sample.gaussian)]);
    // The first output's name, a little in from the box's right edge.
    let out = port_at(w.sample.graph.node(w.sample.median).unwrap().pos, 1, 0, true);
    assert_eq!(w.click(out - vec2(30.0, 0.0)), vec![CanvasEvent::Output(OutRef::new(w.sample.median, "result"))]);
    // The file's box gives an output for each channel.
    let file_out = port_at(w.sample.graph.node(w.sample.file).unwrap().pos, 1, 1, true);
    assert_eq!(w.click(file_out - vec2(30.0, 0.0)), vec![CanvasEvent::Output(OutRef::new(w.sample.file, "BF"))]);
}

#[test]
fn a_click_on_empty_canvas_is_nothing_and_dragging_it_pans() {
    let mut w = Window::new();
    let empty = w.canvas.views[&1].to_global.inverse() * pos2(860.0, 570.0);
    assert!(w.click(empty).is_empty());
    let before = w.canvas.views[&1].to_global;
    let (a, b) = (w.at(empty), w.at(empty) - vec2(60.0, 40.0));
    let button = |at, pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    w.frame(vec![egui::Event::PointerMoved(a)]);
    w.frame(vec![button(a, true)]);
    for k in 1..=4 {
        let step = a + (b - a) * (k as f32 / 4.0);
        assert!(w.frame(vec![egui::Event::PointerMoved(step)]).is_empty());
    }
    assert!(w.frame(vec![button(b, false)]).is_empty());
    let after = w.canvas.views[&1].to_global;
    assert_eq!(after.scaling, before.scaling);
    assert!(after.translation.x < before.translation.x && after.translation.y < before.translation.y, "{before:?} {after:?}");
}

#[test]
fn dragging_a_box_says_where_it_has_gone_and_draws_it_there() {
    let mut w = Window::new();
    let id = w.sample.median;
    let (r, scale) = (w.rect_of(id), w.canvas.views[&1].to_global.scaling);
    let start = w.at(r.center());
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    w.frame(vec![egui::Event::PointerMoved(start)]);
    w.frame(vec![button(start, true)]);
    let mut moved = Vec::new();
    for k in 1..=6 {
        moved.extend(w.frame(vec![egui::Event::PointerMoved(start + vec2(10.0, 5.0) * k as f32)]));
    }
    let Some(CanvasEvent::Moved(who, [x, y])) = moved.last().cloned() else { panic!("{moved:?}") };
    assert_eq!(who, id);
    // To the right and down, by about what the pointer moved, in the canvas's own units.
    let (dx, dy) = (x - r.left(), y - r.top());
    assert!(dx > 20.0 / scale && dx <= 60.0 / scale + 0.01 && dy > 10.0 / scale && dy <= 30.0 / scale + 0.01, "{dx} {dy}");
    // It is drawn there at once, though the graph has not been told.
    assert_eq!(w.canvas.moving.map(|m| m.1), Some([x, y]));
    assert_eq!(w.rect_of(id).left_top(), pos2(x, y));
    // Let go: nothing is in hand.
    w.frame(vec![button(start + vec2(60.0, 30.0), false)]);
    assert!(w.canvas.moving.is_none());
}

#[test]
fn the_arrow_eye_and_cross_on_a_title_say_what_they_are() {
    let mut w = Window::new();
    let id = w.sample.gaussian;
    let r = w.rect_of(id);
    let mid = r.top() + TITLE_H * 0.5;
    // The arrow at the left steps the box on: from its picture to opened out.
    assert_eq!(w.click(pos2(r.left() + 13.0, mid)), vec![CanvasEvent::Size(id, 2)]);
    // The cross at the right; the eye left of it.
    assert_eq!(w.click(pos2(r.right() - 13.0, mid)), vec![CanvasEvent::Delete(id)]);
    assert_eq!(w.click(pos2(r.right() - 35.0, mid)), vec![CanvasEvent::Switch(id, false)]);
    // The file's box has neither an eye nor a cross: a click there is a click on the box.
    let f = w.rect_of(w.sample.file);
    let mid = f.top() + TITLE_H * 0.5;
    assert_eq!(w.click(pos2(f.right() - 13.0, mid)), vec![CanvasEvent::Box(w.sample.file)]);
    assert_eq!(w.click(pos2(f.right() - 35.0, mid)), vec![CanvasEvent::Box(w.sample.file)]);
}

#[test]
fn a_box_with_its_title_only_has_its_first_output_on_the_title() {
    let mut w = Window::new();
    let id = w.sample.gaussian;
    let tall = w.rect_of(id).height();
    w.sample.graph.set_size(id, 0);
    assert_eq!(w.rect_of(id).height(), TITLE_H);
    assert!(tall > TITLE_H);
    w.frame(vec![]);
    let at = port_at(w.sample.graph.node(id).unwrap().pos, 0, 0, true);
    assert_eq!(w.click(at), vec![CanvasEvent::Output(OutRef::new(id, "result"))]);
}

#[test]
fn a_click_on_the_add_button_opens_a_menu_for_the_caller_to_fill() {
    let mut w = Window::new();
    let frame = |w: &mut Window, events: Vec<egui::Event>| {
        let summary = |_: BoxId| String::new();
        let (canvas, sample, ctx) = (&mut w.canvas, &w.sample, &w.ctx);
        let input = CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &[], also: &[], second: None, more: &[], shown: None, errors: &w.errors, summary: &summary, looks: &w.looks, map: Colormap::GREY, window: None };
        let (mut at, mut menu) = (Pos2::ZERO, false);
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| {
            let add = canvas.show(ui, &input, SCREEN).add.unwrap();
            at = add.rect.center();
            menu = egui::Popup::menu(&add).show(|ui| ui.label("a menu")).is_some();
        });
        out.textures_delta.clear();
        (at, menu)
    };
    let (at, open) = frame(&mut w, vec![]);
    assert!(!open);
    let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    frame(&mut w, vec![egui::Event::PointerMoved(at)]);
    frame(&mut w, vec![button(true)]);
    frame(&mut w, vec![button(false)]);
    assert!(frame(&mut w, vec![]).1, "the menu is open after the click");
}

#[test]
fn the_strip_has_an_add_button_and_a_file_has_a_view_of_its_own() {
    let mut w = Window::new();
    let kept = w.canvas.views[&1].to_global;
    let summary = |_: BoxId| String::new();
    let (canvas, sample, ctx) = (&mut w.canvas, &w.sample, &w.ctx);
    let input = CanvasInput { pal: &crate::style::DARK, file: 2, file_name: "b.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &[], also: &[], second: None, more: &[], shown: None, errors: &w.errors, summary: &summary, looks: &w.looks, map: Colormap::GREY, window: None };
    let mut add = false;
    let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), ..Default::default() }, |ui| add = canvas.show(ui, &input, SCREEN).add.is_some());
    out.textures_delta.clear();
    assert!(add);
    assert_eq!(w.canvas.views[&1].to_global, kept);
    assert!(w.canvas.views.contains_key(&2));
}
// ---- wires

/// A press at `a`, moves to `b` (canvas coordinates) and, with `let_go`, the release.
fn pull(w: &mut Window, a: Pos2, b: Pos2, let_go: bool) -> Vec<CanvasEvent> {
    let (sa, sb) = (w.at(a), w.at(b));
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    w.frame(vec![egui::Event::PointerMoved(sa)]);
    w.frame(vec![button(sa, true)]);
    let mut done = Vec::new();
    for k in 1..=6 {
        done.extend(w.frame(vec![egui::Event::PointerMoved(sa + (sb - sa) * (k as f32 / 6.0))]));
    }
    if let_go {
        done.extend(release(w, b));
    }
    done
}

fn release(w: &mut Window, b: Pos2) -> Vec<CanvasEvent> {
    let sb = w.at(b);
    let done = w.frame(vec![egui::Event::PointerButton { pos: sb, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() }]);
    w.frame(vec![]);
    done
}

fn key(w: &mut Window, key: egui::Key) -> Vec<CanvasEvent> {
    let event = |pressed| egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() };
    let done = w.frame(vec![event(true)]);
    w.frame(vec![event(false)]);
    done
}

/// Where the name of the `row`-th output of a box is, and where its `row`-th input dot is.
fn out_name(w: &Window, id: BoxId, row: usize) -> Pos2 {
    port_at(w.sample.graph.node(id).unwrap().pos, 1, row, true) - vec2(30.0, 0.0)
}
fn in_dot(w: &Window, id: BoxId, row: usize) -> Pos2 {
    port_at(w.sample.graph.node(id).unwrap().pos, 1, row, false) + vec2(25.0, 0.0)
}

const IMAGE: &str = fsb_engine::graph::FilterBox::IMAGE;

#[test]
fn a_point_is_over_the_port_of_its_row_on_the_side_it_is_on() {
    let rect = |size| Rect::from_min_size(pos2(100.0, 50.0), vec2(BOX_W, box_size(size, 3, 2)[1]));
    let r = rect(1);
    let row = |n: f32| r.top() + TITLE_H + ROW_H * (n + 0.5);
    let (left, right) = (r.left() + 30.0, r.right() - 30.0);
    // Three input rows on the left, two output rows on the right.
    for n in 0..3 {
        assert_eq!(port_over(r, 1, 3, 2, None, pos2(left, row(n as f32))), Some(Over::In(n)));
    }
    for n in 0..2 {
        assert_eq!(port_over(r, 1, 3, 2, None, pos2(right, row(n as f32))), Some(Over::Out(n)));
    }
    // Off the rows: the title, below the last row of its side, the picture.
    assert_eq!(port_over(r, 1, 3, 2, None, pos2(left, r.top() + 5.0)), None);
    assert_eq!(port_over(r, 1, 3, 2, None, pos2(right, row(2.0))), None);
    assert_eq!(port_over(r, 1, 3, 2, None, pos2(left, r.bottom() - 10.0)), None);
    // A little outside the box is still on it; further is not.
    assert_eq!(port_over(r, 1, 3, 2, None, pos2(r.left() - 8.0, row(1.0))), Some(Over::In(1)));
    assert_eq!(port_over(r, 1, 3, 2, None, pos2(r.left() - 30.0, row(1.0))), None);
    // A box with its title only has one dot each side, anywhere on the title.
    let t = rect(0);
    assert_eq!(port_over(t, 0, 3, 2, None, pos2(t.left() + 20.0, t.center().y)), Some(Over::In(0)));
    assert_eq!(port_over(t, 0, 3, 2, None, pos2(t.right() - 20.0, t.top() + 2.0)), Some(Over::Out(0)));
    // A box with no inputs has nothing on its left.
    assert_eq!(port_over(r, 1, 0, 2, None, pos2(left, row(0.0))), None);
    // The input area of a box with a free dot, off every row, is that dot; only inside the box.
    assert_eq!(port_over(r, 1, 3, 2, Some(2), pos2(left, r.bottom() - 10.0)), Some(Over::In(2)));
    assert_eq!(port_over(r, 1, 3, 2, Some(2), pos2(r.left() - 8.0, r.bottom() + 5.0)), None);
    assert_eq!(port_over(r, 1, 3, 2, Some(2), pos2(right, r.bottom() - 10.0)), None);
}

#[test]
fn a_wire_pulled_from_an_output_to_an_input_is_made_without_moving_the_box() {
    let mut w = Window::new();
    let (file, wiener) = (w.sample.file, w.sample.wiener);
    let to = InRef { node: wiener, input: IMAGE };
    let (a, b) = (out_name(&w, file, 1), in_dot(&w, wiener, 0));
    let before = w.sample.graph.node(file).unwrap().pos;
    let view = w.canvas.views[&1].to_global;
    let done = pull(&mut w, a, b, true);
    assert_eq!(done, vec![CanvasEvent::Connect { from: OutRef::new(file, "BF"), kind: DataKind::Image, to, was: None }]);
    // Nothing was moved, and the view did not pan.
    assert_eq!(w.sample.graph.node(file).unwrap().pos, before);
    assert_eq!(w.canvas.views[&1].to_global, view);
    assert!(w.canvas.hand.is_none());
}

#[test]
fn a_wire_that_would_make_a_loop_is_red_with_its_reason_and_is_not_made() {
    let mut w = Window::new();
    let (gaussian, median) = (w.sample.gaussian, w.sample.median);
    // The median reads the Gaussian: the median's output into the Gaussian's input is a loop.
    let (a, b) = (out_name(&w, median, 0), in_dot(&w, gaussian, 0));
    assert!(pull(&mut w, a, b, false).is_empty());
    assert_eq!(w.canvas.reason.as_deref(), Some("Would make a loop"));
    assert!(release(&mut w, b).is_empty());
    assert!(w.canvas.hand.is_none() && w.canvas.reason.is_none());
    // Onto the middle of a box, which is no port: nothing made.
    let wiener = w.rect_of(w.sample.wiener);
    assert!({ let (a, b) = (out_name(&w, median, 0), wiener.center()); pull(&mut w, a, b, true) }.is_empty());
}

#[test]
fn esc_drops_a_wire_in_hand() {
    let mut w = Window::new();
    let (file, wiener) = (w.sample.file, w.sample.wiener);
    let (a, b) = (out_name(&w, file, 1), in_dot(&w, wiener, 0));
    pull(&mut w, a, b, false);
    assert!(w.canvas.hand.is_some());
    key(&mut w, egui::Key::Escape);
    assert!(w.canvas.hand.is_none());
    assert!(release(&mut w, b).is_empty());
}

#[test]
fn a_wire_picked_up_by_its_input_is_moved_cut_or_left() {
    let mut w = Window::new();
    let s = &w.sample;
    let (file, gaussian, median, wiener) = (s.file, s.gaussian, s.median, s.wiener);
    let input = |id| InRef { node: id, input: IMAGE };
    // Let go on another input: it goes there, and the old one is named.
    let done = { let (a, b) = (in_dot(&w, wiener, 0), in_dot(&w, median, 0)); pull(&mut w, a, b, true) };
    assert_eq!(done, vec![CanvasEvent::Connect { from: OutRef::new(file, "HAADF"), kind: DataKind::Image, to: input(median), was: Some((input(wiener), 0)) }]);
    // Let go on empty canvas: it is cut.
    let empty = w.canvas.views[&1].to_global.inverse() * pos2(860.0, 570.0);
    assert_eq!({ let (a, b) = (in_dot(&w, gaussian, 0), empty); pull(&mut w, a, b, true) }, vec![CanvasEvent::Disconnect(input(gaussian), 0)]);
    // Let go on a box but not on a port: nothing, and the wire is where it was.
    let on_box = w.rect_of(median).center();
    assert!({ let (a, b) = (in_dot(&w, gaussian, 0), on_box); pull(&mut w, a, b, true) }.is_empty());
    // Let go where it was picked up: nothing.
    assert!({ let (a, b) = (in_dot(&w, gaussian, 0), in_dot(&w, gaussian, 0) + vec2(60.0, 0.0)); pull(&mut w, a, b, true) }.is_empty());
}

#[test]
fn a_wire_can_be_pulled_from_an_input_back_to_an_output() {
    let mut w = Window::new();
    let (file, gaussian) = (w.sample.file, w.sample.gaussian);
    // An input with no wire: the Gaussian's, taken away by hand in the graph.
    w.sample.graph.disconnect(InRef { node: gaussian, input: IMAGE }, 0);
    w.frame(vec![]);
    let done = { let (a, b) = (in_dot(&w, gaussian, 0), out_name(&w, file, 1)); pull(&mut w, a, b, true) };
    assert_eq!(done, vec![CanvasEvent::Connect { from: OutRef::new(file, "BF"), kind: DataKind::Image, to: InRef { node: gaussian, input: IMAGE }, was: None }]);
}

#[test]
fn a_wire_is_cut_by_clicking_it_and_pressing_delete_or_by_right_clicking_it_or_its_ends() {
    let mut w = Window::new();
    let (file, gaussian) = (w.sample.file, w.sample.gaussian);
    let to = InRef { node: gaussian, input: IMAGE };
    let node = |w: &Window, id| w.sample.graph.node(id).unwrap().pos;
    let mid = curve_at(&curve(port_at(node(&w, file), 1, 0, true), port_at(node(&w, gaussian), 1, 0, false)), 0.5);
    // Clicked, then Delete.
    assert!(w.click(mid).is_empty());
    assert_eq!(key(&mut w, egui::Key::Delete), vec![CanvasEvent::Disconnect(to, 0)]);
    // Delete with nothing clicked: nothing, as no box is selected here.
    assert!(key(&mut w, egui::Key::Delete).is_empty());
    // Right-click on the wire, on its input, on its output.
    let right = |w: &mut Window, q: Pos2| {
        let at = w.at(q);
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() };
        w.frame(vec![egui::Event::PointerMoved(at)]);
        w.frame(vec![button(true)]);
        let done = w.frame(vec![button(false)]);
        w.frame(vec![]);
        done
    };
    assert_eq!(right(&mut w, mid), vec![CanvasEvent::Disconnect(to, 0)]);
    let dot = in_dot(&w, gaussian, 0);
    assert_eq!(right(&mut w, dot), vec![CanvasEvent::Disconnect(to, 0)]);
    let name = out_name(&w, file, 0);
    assert_eq!(right(&mut w, name), vec![CanvasEvent::DisconnectOutput(OutRef::new(file, "HAADF"))]);
}

#[test]
fn delete_on_the_canvas_removes_the_filters_that_are_selected_and_not_the_file() {
    let mut w = Window::new();
    let id = w.sample.median;
    let selected = [id, w.sample.file];
    let summary = |_: BoxId| String::new();
    let frame = |w: &mut Window, events: Vec<egui::Event>| {
        let (canvas, sample, ctx) = (&mut w.canvas, &w.sample, &w.ctx);
        let input = CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &selected, also: &[], second: None, more: &[], shown: None, errors: &w.errors, summary: &summary, looks: &w.looks, map: Colormap::GREY, window: None };
        let mut done = Vec::new();
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| done = canvas.show(ui, &input, SCREEN).events);
        out.textures_delta.clear();
        done
    };
    let at = w.at(w.rect_of(id).center());
    frame(&mut w, vec![egui::Event::PointerMoved(at)]);
    let event = |pressed| egui::Event::Key { key: egui::Key::Delete, physical_key: None, pressed, repeat: false, modifiers: Default::default() };
    assert_eq!(frame(&mut w, vec![event(true)]), vec![CanvasEvent::Delete(id)]);
}

/// The sample drawn with these boxes selected and these the others selected with them.
fn frame_selected(w: &mut Window, selected: &[BoxId], also: &[BoxId], events: Vec<egui::Event>) -> Vec<CanvasEvent> {
    let summary = |_: BoxId| String::new();
    let (canvas, sample, ctx) = (&mut w.canvas, &w.sample, &w.ctx);
    let input = CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &sample.graph, shapes: &sample.shapes, selected, also, second: None, more: &[], shown: None, errors: &w.errors, summary: &summary, looks: &w.looks, map: Colormap::GREY, window: None };
    let mut done = Vec::new();
    let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| done = canvas.show(ui, &input, SCREEN).events);
    out.textures_delta.clear();
    done
}

#[test]
fn a_click_with_shift_adds_the_box_and_a_click_with_ctrl_is_still_the_second_of_two() {
    let mut w = Window::new();
    let at = w.at(w.rect_of(w.sample.median).center());
    let click = |w: &mut Window, m: egui::Modifiers| {
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: m };
        w.frame(vec![egui::Event::PointerMoved(at)]);
        w.frame(vec![egui::Event::ModifiersChanged(m), button(true)]);
        let done = w.frame(vec![button(false)]);
        w.frame(vec![egui::Event::ModifiersChanged(egui::Modifiers::NONE)]);
        done
    };
    assert_eq!(click(&mut w, egui::Modifiers::SHIFT), vec![CanvasEvent::AddBox(w.sample.median)]);
    assert_eq!(click(&mut w, egui::Modifiers::COMMAND), vec![CanvasEvent::SecondBox(w.sample.median)]);
}

#[test]
fn delete_removes_the_boxes_selected_with_the_one_clicked_last_and_ctrl_c_v_d_say_so_on_the_canvas() {
    let mut w = Window::new();
    let (a, b) = (w.sample.gaussian, w.sample.median);
    let at = w.at(w.rect_of(b).center());
    frame_selected(&mut w, &[b], &[a], vec![egui::Event::PointerMoved(at)]);
    let key = |k, pressed| egui::Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers: egui::Modifiers::NONE };
    let mut deleted = frame_selected(&mut w, &[b], &[a], vec![key(egui::Key::Delete, true)]);
    deleted.sort_by_key(|e| format!("{e:?}"));
    assert_eq!(deleted, vec![CanvasEvent::Delete(b), CanvasEvent::Delete(a)].into_iter().map(|e| (format!("{e:?}"), e)).collect::<std::collections::BTreeMap<_, _>>().into_values().collect::<Vec<_>>());
    let ctrl = |k| egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::COMMAND };
    assert_eq!(frame_selected(&mut w, &[b], &[a], vec![ctrl(egui::Key::C)]), vec![CanvasEvent::Copy]);
    assert!(matches!(frame_selected(&mut w, &[b], &[a], vec![ctrl(egui::Key::V)]).as_slice(), [CanvasEvent::Paste(Some(_))]));
    assert_eq!(frame_selected(&mut w, &[b], &[a], vec![ctrl(egui::Key::D)]), vec![CanvasEvent::Duplicate]);
}

#[test]
fn dragging_one_of_several_selected_moves_them_all_by_the_same() {
    let mut w = Window::new();
    let (a, b) = (w.sample.gaussian, w.sample.median);
    let (ra, rb) = (w.rect_of(a), w.rect_of(b));
    let start = w.at(rb.center());
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    frame_selected(&mut w, &[b], &[a], vec![egui::Event::PointerMoved(start)]);
    frame_selected(&mut w, &[b], &[a], vec![button(start, true)]);
    let mut moved = Vec::new();
    for k in 1..=4 {
        moved.extend(frame_selected(&mut w, &[b], &[a], vec![egui::Event::PointerMoved(start + vec2(0.0, 10.0) * k as f32)]));
    }
    let Some(CanvasEvent::MovedAll(all)) = moved.last().cloned() else { panic!("{moved:?}") };
    let place = |id: BoxId| all.iter().find(|m| m.0 == id).map(|m| m.1).unwrap();
    assert_eq!(all.len(), 2);
    let (da, db) = (place(a)[1] - ra.top(), place(b)[1] - rb.top());
    assert!(da > 5.0 && (da - db).abs() < 0.01, "{da} {db}");
    // The one not dragged is drawn there at once too.
    assert_eq!(w.canvas.moving_with.len(), 1);
    frame_selected(&mut w, &[b], &[a], vec![button(start + vec2(0.0, 40.0), false)]);
    assert!(w.canvas.moving.is_none() && w.canvas.moving_with.is_empty());
}

/// The sample with a Mix that has two wires into it.
fn with_mix() -> (Window, BoxId) {
    use fsb_engine::graph::{Mix, Node};
    let mut w = Window::new();
    let node = Node::new(What::Box(std::sync::Arc::new(Mix)), vec![fsb_engine::filters::Value::Choice(1)]);
    let id = node.id;
    let (gaussian, median) = (w.sample.gaussian, w.sample.median);
    w.sample.graph.add(node);
    for from in [gaussian, median] {
        w.sample.graph.connect(OutRef::new(from, "result"), DataKind::Image, InRef { node: id, input: Mix::IN }).unwrap();
    }
    w.sample.shapes = super::sample::shapes_of(&w.sample.graph);
    let counts = port_counts(&w.sample.graph, &w.sample.shapes);
    w.sample.graph.tidy(&|n| box_size(n.size.min(1), counts[&n.id].0, counts[&n.id].1));
    w.canvas.fit(1);
    for _ in 0..4 {
        w.frame(vec![]);
    }
    (w, id)
}

#[test]
fn an_input_that_takes_many_wires_has_a_dot_for_each_and_a_free_one() {
    let (w, mix) = with_mix();
    let input = w.input();
    let b = w.canvas.place(&input).into_iter().find(|b| b.node.id == mix).unwrap();
    assert_eq!(b.slots.len(), 3);
    assert_eq!(b.slots.iter().map(|s| s.wired).collect::<Vec<_>>(), vec![true, true, false]);
    assert_eq!(b.free_row(), Some(2));
    // The box is a row taller than for its two wires.
    assert_eq!(b.rect.height(), box_size(1, 3, 1)[1]);
    let counts = port_counts(&w.sample.graph, &w.sample.shapes);
    assert_eq!(counts[&mix].0, 3);
    assert_eq!(counts[&w.sample.gaussian].0, 1);
}

#[test]
fn a_wire_let_go_on_the_input_area_of_a_mix_goes_to_its_free_dot_and_dragging_among_the_dots_reorders() {
    let (mut w, mix) = with_mix();
    let (file, wiener) = (w.sample.file, w.sample.wiener);
    let to = InRef { node: mix, input: fsb_engine::graph::Mix::IN };
    // On the picture area of the box, off every row: still the free dot.
    let r = w.rect_of(mix);
    let done = { let (a, b) = (out_name(&w, file, 1), pos2(r.left() + 30.0, r.bottom() - 15.0)); pull(&mut w, a, b, true) };
    assert_eq!(done, vec![CanvasEvent::Connect { from: OutRef::new(file, "BF"), kind: DataKind::Image, to, was: None }]);
    // On the right half of the box: nothing.
    assert!({ let (a, b) = (out_name(&w, wiener, 0), pos2(r.right() - 30.0, r.bottom() - 15.0)); pull(&mut w, a, b, true) }.is_empty());
    // The second wire let go on the first dot: it moves up.
    let done = { let (a, b) = (in_dot(&w, mix, 1), in_dot(&w, mix, 0)); pull(&mut w, a, b, true) };
    assert_eq!(done, vec![CanvasEvent::Reorder(to, 1, 0)]);
    // The first let go on the free dot: it moves to the end.
    let done = { let (a, b) = (in_dot(&w, mix, 0), in_dot(&w, mix, 2)); pull(&mut w, a, b, true) };
    assert_eq!(done, vec![CanvasEvent::Reorder(to, 0, 1)]);
}
