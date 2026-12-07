input  =[]
output = []
datadir = 'content/drive'

for i in categories:
    path = os.path.join(datadir,i)

    for img os.listr(path):

        img_read = imread(os.path.join(path,img))
        img_resize = resize(img_read,(150,150,1))
        input.append(img_resize)
        output.append(categories.index(i))
