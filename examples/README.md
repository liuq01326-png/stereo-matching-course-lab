# Examples

No sample images are included in this upload version.

Use your own local stereo pairs or public datasets whose license allows reuse. Keep large or private data outside the repository, or place it under ignored paths such as `data/`.

Suggested sparse matching layout:

```text
data/sparse/
  pair_01/
    1.jpg
    2.jpg
```

Suggested dense stereo layout:

```text
data/dense/
  pair_01/
    left.png
    right.png
    disp.png
```

The scripts accept explicit paths, so the data does not need to be inside this repository.
