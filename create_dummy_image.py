from PIL import Image

# Create a 3x3 image
img = Image.new('RGB', (3, 3), color = 'red')
img.save('dummy.png')
