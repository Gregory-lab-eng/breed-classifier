from fastai.vision.all import *
import re

def main():
    path = untar_data(URLs.PETS)
    Path.BASE_PATH = path

    fname = (path/"images").ls()[0]
    print(re.findall(r'(.+)_\d+.jpg$', fname.name))  # Optional debug

    pets = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_items=get_image_files,
        splitter=RandomSplitter(seed=42),
        get_y=using_attr(RegexLabeller(r'(.+)_\d+.jpg$'), 'name'),
        item_tfms=Resize(460),
        batch_tfms=aug_transforms(size=224, min_scale=0.75)
    )

    dls = pets.dataloaders(path/"images")

    learn = vision_learner(dls, resnet34, metrics=error_rate)
    learn.fine_tune(3)

    learn.export('pet_breed_classifier.pkl')


