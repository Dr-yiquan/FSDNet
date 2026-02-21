dataset_config = dict(
    type = 'CDD',
    data_root = '/home/xxj/Data/CDD/',
    train_mode = dict(
        transform = dict(
            RandomSizeAndCrop = {"size": 256, "crop_nopad": False},
            RandomHorizontallyFlip = None,
            RandomVerticalFlip = None,
            RandomGaussianBlur = None,
        ),
        loader = dict(
            batch_size = 16,
            num_workers = 8,
            pin_memory=True,
            shuffle = True,
            drop_last = True
        ),
    ),
    
    val_mode = dict(
        transform = dict(
            # RandomSizeAndCrop = {"size": 512, "crop_nopad": False},
        ),
        loader = dict(
            batch_size = 16,
            num_workers = 8,
            pin_memory=True,
            shuffle = False,
            drop_last = False
        )
    ),

    test_mode = dict(
        transform = dict(
            # RandomSizeAndCrop = {"size": 512, "crop_nopad": False},
        ),
        loader = dict(
            batch_size = 16,
            num_workers = 8,
            pin_memory=True,
            shuffle = False,
            drop_last = False
        )
    ),
)
