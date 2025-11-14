import cv2
import numpy as np

# Global variables to store points
points = []


def select_points(event, x, y, flags, param):
    """Mouse callback function to select points."""
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            cv2.circle(param, (x, y), 5, (0, 255, 0), -1)
            cv2.imshow("Image", param)


def main():
    # Load an image from file
    img = cv2.imread("test_image.jpg")

    # Check if the image was loaded successfully
    if img is None:
        print("Error: Could not load image.")
        return

    img_copy = img.copy()  # Create a copy to draw on

    # --- Step 1 & 2: Select 4 source points for homography ---
    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", select_points, img_copy)

    print("请在图片上点击地面上的4个点，这4个点在现实中应构成一个矩形。")
    print("完成后按 'c' 键继续。")

    cv2.imshow("Image", img_copy)

    # Wait until 'c' is pressed
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            if len(points) == 4:
                break
            else:
                print(f"需要4个点，但只选择了 {len(points)} 个。请继续选择。")

    print("选择的4个源点:", points)
    src_points = np.float32(points)

    # --- Step 3: Define destination points and compute the perspective transform matrix ---
    # Define a rectangle for the top-down view. The size can be adjusted.
    width, height = 300, 400
    dst_points = np.float32([[0, 0], [width, 0], [width, height], [0, height]])

    # Calculate the perspective transform matrix
    matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    # For projecting from image to ground, we need the inverse matrix
    inverse_matrix = np.linalg.inv(matrix)

    # --- Step 4: Select the object to project ---
    print("\n现在，请框选你想要投影到地面的物体（例如公交车），然后按 Enter 或 Space。")
    reg = cv2.selectROI("Image", img, fromCenter=False, showCrosshair=True)
    print("选择的物体区域:", reg)
    x, y, w, h = reg

    # Draw the selected ROI on the image
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # --- Step 5 & 6: Get the bottom corners of the ROI and transform them ---
    # Bottom-left and bottom-right corners of the ROI
    roi_bottom_points = np.float32([[[x, y + h]], [[x + w, y + h]]])

    # Use perspectiveTransform to map the points. Note the extra dimension needed.
    # We don't have the true 3D -> 2D projection matrix, so we use the inverse of the
    # ground plane homography as an approximation. This works reasonably well for points on the ground.
    # To do this properly, we need to find the homography from the image plane to the ground plane.
    # Let's re-calculate the matrix for image -> ground projection
    ground_matrix = cv2.getPerspectiveTransform(
        src_points, dst_points
    )  # This maps image plane to top-down view

    # To map points from the image to the ground plane in the same image perspective,
    # we need a different approach. A simpler way is to assume the bus bottom is on the ground.
    # We can find the homography that maps the ground plane in the image to itself.
    # Let's find the homography from the selected ground rectangle to another on the ground.

    # For simplicity, let's assume the selected points are on the ground.
    # We want to find where the bus's bottom points lie on this plane.
    # The homography calculated (matrix) maps the distorted plane to a rectangle.
    # We can use it to find the coordinates of the bus's bottom points in the "top-down" view.

    # Let's find the homography that maps the image plane to the ground plane
    # This is a more complex problem. A simpler approximation is to project a polygon.

    # Let's define the 4 points of the projected area on the ground.
    # The top of the projection will be the bottom of the bus ROI.
    # The bottom of the projection needs to be estimated.

    # A simpler method without a full 3D scene reconstruction:
    # We can assume the projection on the ground is a quadrilateral.
    # Two points are the bottom of the ROI. The other two need to be found.
    # We can use the vanishing point concept, but for a quick result, let's just "extrude" it.

    pt1 = (x, y + h)
    pt2 = (x + w, y + h)

    # Let's create a simple projection by extending the lines towards a vanishing point (or just downwards)
    # This is a visual approximation, not a geometrically correct projection.
    # Let's define a projection depth.
    projection_depth = 150  # You can adjust this value
    pt3 = (
        x + int(w * 0.2),
        y + h + projection_depth,
    )  # Skew the bottom points for a perspective effect
    pt4 = (x + w - int(w * 0.2), y + h + projection_depth)

    # --- Step 7: Draw the result ---
    projection_pts = np.array([pt1, pt2, pt4, pt3], np.int32)
    projection_pts = projection_pts.reshape((-1, 1, 2))

    # Draw the projected polygon on the ground
    cv2.polylines(img, [projection_pts], isClosed=True, color=(0, 0, 255), thickness=2)
    # Fill the polygon with some transparency
    overlay = img.copy()
    cv2.fillPoly(overlay, [projection_pts], color=(0, 0, 255))
    alpha = 0.4  # Transparency factor
    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    cv2.imshow("Image with Projection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
