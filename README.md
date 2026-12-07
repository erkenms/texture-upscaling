# texture-upscaling

I wanted sharper textures for an old isometric game. They're 64 to 512 px and block-compressed,
so on a modern screen they look soft and smeared. Every model here runs at 4x, and the result is
scaled down to 2x, the size that ships.

## Result

**4xNomos2_realplksr_dysample.** It's one of the fastest, and it reads the art the way the artist
meant it: the square purple specks in the grass come out as small round flowers. Only it and
Real-ESRGAN x4plus did that, and x4plus smooths grass and stone into plastic.

### Grass

![grass](sheets/ground-grass.png)

### Paving

![paving](sheets/ground-paving.png)

### Icon

![icon](sheets/ui-icon.png)

Character skins are compressed hardest, and there it sharpens the compression blocks into
stair-steps. Running a block-compression clean-up model first (`+bc1`) fixes that and leaves the
ground as it was.

## Models

| Run | Model | s / image, M1 |
| --- | --- | ---: |
| x4plus | [RealESRGAN_x4plus](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) | 20.9 |
| x2plus | [RealESRGAN_x2plus](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth) | 2.0 |
| ultrasharp-v2 | [4x-UltraSharpV2](https://huggingface.co/Kim2091/UltraSharpV2) | 57.3 |
| texture-dat2 | [4xTextureDAT2_otf](https://github.com/Phhofm/models/releases/tag/4xTextureDAT2_otf) | 50.1 |
| nomos2-dat2 | [4xNomos2_hq_dat2](https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_dat2) | 47.0 |
| gameai2 | [4x-GameAI-2-0](https://openmodeldb.info/models/4x-GameAI-2-0) | 7.2 |
| **nomos2-plksr** | [4xNomos2_realplksr_dysample](https://github.com/Phhofm/models/releases/tag/4xNomos2_realplksr_dysample) | 4.9 |
| nomos2-dat2+bc1 | | 53.4 |
| gameai2+bc1 | | 13.0 |
| gameai2+dxt | | 13.0 |
| **nomos2-plksr+bc1** | | 11.8 |

Runs with `+bc1` or `+dxt` first pass the image through
[1x-BC1-smooth2](https://openmodeldb.info/models/1x-BC1-smooth2) or
[1x-DXTDecompressor-Source-V3](https://openmodeldb.info/models/1x-DXTDecompressor-Source-V3),
which undo block compression.

## Running it

```sh
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

Download the models above into `models/`, then check them:

```sh
shasum -c models.sha256
```

Put the textures in `samples/` as PNGs, then:

```sh
venv/bin/python upscale.py nomos2-plksr nomos2-plksr+bc1
venv/bin/python compare.py x4plus nomos2-plksr nomos2-plksr+bc1
```

`upscale.py` writes to `out/` and runs every model when given no names; `compare.py` writes the
images in `sheets/`.
