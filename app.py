from flask import Flask, render_template, request, redirect, url_for
import cv2
import numpy as np
from sklearn.cluster import KMeans
import base64

app = Flask(__name__)

@app.route("/")
def hello_world():
    return render_template('home.html', paint_needed=None)

@app.route("/visualize", methods=["POST"])
def visualize():
    if "image" not in request.files:
        return redirect(url_for("hello_world"))

    image = request.files["image"]
    color_hex = request.form.get("color", "#ff0000")

    if image.filename == "":
        return redirect(url_for("hello_world"))

    # Convert hex to BGR
    color_hex = color_hex.lstrip('#')
    color_rgb = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
    color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

    # Read the image
    in_memory_file = np.frombuffer(image.read(), np.uint8)
    img = cv2.imdecode(in_memory_file, cv2.IMREAD_COLOR)

    # For simplicity, we'll just change the color of the most dominant color cluster.
    # A more advanced approach would involve semantic segmentation to identify walls.

    # Reshape the image to be a list of pixels
    pixels = img.reshape((-1, 3))
    pixels = np.float32(pixels)

    # Perform K-means clustering to find the most dominant color
    n_colors = 5
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, .1)
    flags = cv2.KMEANS_RANDOM_CENTERS
    _, labels, palette = cv2.kmeans(pixels, n_colors, None, criteria, 10, flags)
    _, counts = np.unique(labels, return_counts=True)

    # Find the most frequent color
    dominant_color = palette[np.argmax(counts)]

    # Create a mask for the dominant color
    lower_bound = np.array(dominant_color - 50, dtype=np.uint8)
    upper_bound = np.array(dominant_color + 50, dtype=np.uint8)
    mask = cv2.inRange(img, lower_bound, upper_bound)

    # Change the color of the masked area
    img[mask > 0] = color_bgr

    # Encode the image to be displayed
    _, buffer = cv2.imencode('.jpg', img)
    img_str = base64.b64encode(buffer).decode('utf-8')

    return render_template("visualize.html", img_str=img_str)

@app.route("/calculate", methods=["POST"])
def calculate():
    try:
        length = float(request.form["length"])
        width = float(request.form["width"])
        height = float(request.form["height"])
    except (ValueError, KeyError):
        return redirect(url_for("hello_world"))

    # Calculate the area of the walls and ceiling
    wall_area = 2 * (length * height + width * height)
    ceiling_area = length * width
    total_area = wall_area + ceiling_area

    # Calculate the amount of paint needed (1 gallon per 350 sq ft)
    paint_needed = total_area / 350

    return render_template("home.html", paint_needed=paint_needed)

if __name__ == "__main__":
    app.run(host='0.0.0.0', debug=True)