from stereo.ui import PANEL_W, Dashboard, ViewState


def test_dashboard_canvas_and_mouse_mapping(pipeline):
    calib = pipeline["calib"]
    dash = Dashboard(calib)
    state = ViewState(probe=(260, 220), probe_text="titik", valid_ratio=0.5, fps=12.0)

    canvas = dash.render(pipeline["left"], pipeline["right"], pipeline["result"], state)
    assert canvas.shape == (dash.canvas_h, dash.canvas_w, 3)
    assert canvas.dtype.name == "uint8"

    scale = PANEL_W / calib.width
    x = int(6 + 260 * scale)
    y = int(40 + 220 * scale)
    assert dash.screen_to_image(x, y) == (260, 220)


def test_dashboard_ignores_clicks_outside_image(pipeline):
    dash = Dashboard(pipeline["calib"])
    assert dash.screen_to_image(0, 0) is None
    assert dash.screen_to_image(dash.canvas_w - 1, dash.canvas_h - 1) is None
