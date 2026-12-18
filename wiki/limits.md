# Limits

What LatentZip does not do well, or not at all.

**Photos only.** The models learned from 800 photos. Screenshots, diagrams and text have hard edges and flat colours that photos rarely have. On a 1956 × 1249 screenshot at quality 3, WebP reaches 34.4 dB at the same size, against 33.8 dB for LatentZip. Use PNG or WebP for such images.

**Four quality levels.** Each level is its own model. There is nothing in between, and nothing above quality 4 (34.8 dB on average). For nearly perfect copies, use another codec.

**It softens fine texture.** Training minimises the squared error, and the safest guess for unpredictable detail is its average. Grass and fur look smoother at quality 1 and 2, where JPEG would show blocks instead.

**It needs the weights.** A `.lz` file can only be opened with the 28 MB model that wrote it. JPEG opens everywhere.

**It is slow.** Tens of milliseconds on a GPU and around half a second on a CPU for a small photo. See [Speed](speed.md).

**Pixels only.** No transparency, no EXIF data, no colour profiles, 8 bits per colour.

**Decoding on every machine is tested on two, not guaranteed.** [The details](determinism.md).

**Not the state of the art.** Newer learned codecs use context models, attention and far larger networks, and beat this one. LatentZip is a compact design from 2018, built to be read and understood. The comparison here is with JPEG and WebP, not with AVIF, HEIC or JPEG XL.
