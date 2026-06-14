from PIL import Image, ImageDraw
import PIL
import random
import math
import numpy as np
import os

# Set the image size
image_size = (21, 63)

shapes = ["triangle", "square", "pentagon"]
p = 0.5


def generate_dataset(save_dir, num_images_to_generate, seed):
    """Generate a simple-shapes dataset.

    Each 64x64 grayscale image is composed of 3 columns (triangle / square /
    pentagon slot). Each shape is independently drawn with probability `p` at a
    random position within its column, so a training image contains at most one
    of each shape. Images with no shapes are skipped. A `meta_data.npz` file
    mapping image index -> list of [shape, x, y, side_length] is saved alongside.
    """
    random.seed(seed)

    overall_figure_meta_data = {}
    correct_meta_data = {}
    count = 0
    num_images_with_one_shape = 0
    num_images_with_two_shapes = 0
    num_images_with_three_shapes = 0
    num_images_with_triangle = 0
    num_images_with_square = 0
    num_images_with_pentagon = 0

    if not os.path.exists(save_dir):
        print(f"Creating directory {save_dir}")
        os.makedirs(save_dir)

    # generous pool: ~12.5% of candidates are all-black and get skipped
    for idx in range(num_images_to_generate * 3):
        image_name = f"{idx}.png"
        overall_figure = []
        overall_figure_meta_data[image_name] = []
        for i in shapes:
            # Create an empty black canvas
            image = Image.new('L', image_size, color=0)
            draw = ImageDraw.Draw(image)

            # Define the area of the square (adjust as needed)
            area = 60  # You can change this value
            prob = 0
            # Calculate the side length of the square
            if i == "square":
                if random.random() <= p:
                    prob = 1
                    side_length = int((area ** 0.5))
                    # Calculate the maximum valid position for the square
                    max_x = image_size[0] - side_length * 2
                    max_y = image_size[1] - side_length * 2

                    # Choose a random position for the square within the image
                    x1 = random.randint(1, max_x)
                    y1 = random.randint(1, max_y)
                    x2 = x1 + side_length
                    y2 = y1 + side_length

                    # Draw the square at the randomly chosen position
                    draw.rectangle([x1, y1, x2, y2], fill=255, outline=255)
                    overall_figure_meta_data[image_name].append(["square", x1, y1, side_length])

            elif i == "triangle":
                if random.random() <= p:
                    prob = 1
                    side_length = int(math.sqrt((4 * area) / (math.sqrt(3))))
                    max_x = image_size[0] - side_length
                    max_y = image_size[1] - side_length

                    # Choose a random position for the triangle within the image
                    x1 = random.randint(0, max_x)
                    y1 = random.randint(0, max_y)

                    # Calculate the coordinates of the triangle's vertices
                    x2 = x1 + side_length
                    y2 = y1
                    x3 = x1 + side_length // 2
                    y3 = y1 + int((side_length * math.sqrt(3)) / 2)

                    # Draw the regular triangle at the randomly chosen position
                    draw.polygon([(x1, y1), (x2, y2), (x3, y3)], fill=255, outline=255)
                    overall_figure_meta_data[image_name].append(["triangle", x1, y1, side_length])
            elif i == "pentagon":
                if random.random() <= p:
                    prob = 1
                    side_length = int(math.sqrt((4 * area) / (math.sqrt(5 * (5 + 2 * math.sqrt(5))))))
                    max_x = image_size[0] - side_length
                    max_y = image_size[1] - side_length
                    angle_offset = 72  # Offset to calculate the next vertex
                    vertices = []
                    x1 = random.randint(side_length, max_x)
                    y1 = random.randint(side_length, max_y)
                    for _ in range(5):
                        x = x1 + side_length * math.cos(math.radians(angle_offset))
                        y = y1 - side_length * math.sin(math.radians(angle_offset))
                        vertices.append((x, y))
                        angle_offset += 72
                    # Draw the regular pentagon at the specified position
                    draw.polygon(vertices, fill=255, outline=255)
                    overall_figure_meta_data[image_name].append(["pentagon", x1, y1, side_length])

            img = np.array(image)
            white_pixels_square = np.sum(img == 255)
            if i == "square" and prob != 0:
                assert white_pixels_square == 64
            if i == "triangle" and prob != 0:
                assert abs(white_pixels_square - 65) <= 2
            if i == "pentagon" and prob != 0:
                assert abs(white_pixels_square - 70) <= 2

            overall_figure.append(img)
        overall_figure = np.concatenate(overall_figure, axis=1)
        if not overall_figure_meta_data[image_name]:
            # all-black image, skip
            pass
        else:
            new_image_array = np.zeros((64, 64), dtype=np.uint8)
            # Copy the original 63x63 image to the top-left of the 64x64 canvas
            new_image_array[0:63, 0:63] = overall_figure
            new_image_array = PIL.Image.fromarray(new_image_array)
            new_image_array.save(os.path.join(save_dir, f"{count}.png"))
            correct_meta_data[count] = overall_figure_meta_data[image_name]
            count += 1
            shapes_list = overall_figure_meta_data[image_name]
            num_shapes = len(shapes_list)
            if num_shapes == 1:
                num_images_with_one_shape += 1
            elif num_shapes == 2:
                num_images_with_two_shapes += 1
            elif num_shapes == 3:
                num_images_with_three_shapes += 1
            for shape_info in shapes_list:
                shape_type = shape_info[0]
                if shape_type == "triangle":
                    num_images_with_triangle += 1
                elif shape_type == "square":
                    num_images_with_square += 1
                elif shape_type == "pentagon":
                    num_images_with_pentagon += 1

        if count >= num_images_to_generate:
            break

    print(f"=== {save_dir} ===")
    print("Number of images with 1 shape:", num_images_with_one_shape)
    print("Number of images with 2 shapes:", num_images_with_two_shapes)
    print("Number of images with 3 shapes:", num_images_with_three_shapes)
    print("Number of images with triangle:", num_images_with_triangle)
    print("Number of images with square:", num_images_with_square)
    print("Number of images with pentagon:", num_images_with_pentagon)
    np.savez(os.path.join(save_dir, "meta_data.npz"), correct_meta_data)


if __name__ == "__main__":
    # Train and test splits, written under Shapes/simple-datasets/ with distinct
    # seeds so the two splits are not identical.
    generate_dataset("simple-datasets/simple-shapes-train", num_images_to_generate=5000, seed=1234)
    generate_dataset("simple-datasets/simple-shapes-test", num_images_to_generate=1000, seed=5678)
