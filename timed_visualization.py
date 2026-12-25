"""Timed desktop previews used by the inspection pipeline."""

import time

PREVIEW_SECONDS = 3.0


def show_plots_for_three_seconds():
    import matplotlib.pyplot as plt

    timers = []
    for figure_number in plt.get_fignums():
        figure = plt.figure(figure_number)
        timer = figure.canvas.new_timer(interval=int(PREVIEW_SECONDS * 1000))
        timer.single_shot = True
        timer.add_callback(plt.close, figure)
        timer.start()
        timers.append((timer, figure))

    try:
        plt.show(block=True)
    finally:
        for timer, figure in timers:
            timer.stop()
            plt.close(figure)


def show_point_cloud_for_three_seconds(
    geometries, *, window_name="Open3D", width=1920, height=1080,
    mesh_show_back_face=False, lookat=None, front=None, up=None, zoom=None,
):
    import open3d as o3d

    visualizer = o3d.visualization.Visualizer()
    if not visualizer.create_window(window_name=window_name, width=width, height=height):
        return

    try:
        for geometry in geometries:
            visualizer.add_geometry(geometry)

        if mesh_show_back_face:
            visualizer.get_render_option().mesh_show_back_face = True

        view = visualizer.get_view_control()
        if lookat is not None:
            view.set_lookat(lookat)
        if front is not None:
            view.set_front(front)
        if up is not None:
            view.set_up(up)
        if zoom is not None:
            view.set_zoom(zoom)

        deadline = time.monotonic() + PREVIEW_SECONDS
        while time.monotonic() < deadline and visualizer.poll_events():
            visualizer.update_renderer()
            time.sleep(1 / 60)
    finally:
        visualizer.destroy_window()


def show_image_for_three_seconds(window_name, image):
    import cv2

    cv2.imshow(window_name, image)
    try:
        cv2.waitKey(int(PREVIEW_SECONDS * 1000))
    finally:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            # The window can already have been closed manually.
            pass
