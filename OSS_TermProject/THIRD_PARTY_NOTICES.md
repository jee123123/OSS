# Third-Party Notices

Score2MIDI's source code is distributed under the [MIT License](LICENSE).
The following dependencies and bundled programs retain their own licenses and
copyright notices.

| Component | License | How it is used | Project |
|---|---|---|---|
| Audiveris 5.11.0 | GNU AGPL-3.0 | Recognizes printed sheet music and exports MusicXML. The Windows installer includes it as a separate executable. | [Release and source](https://github.com/Audiveris/audiveris/releases/tag/5.11.0), [license](https://github.com/Audiveris/audiveris/blob/5.11.0/LICENSE) |
| music21 | BSD-3-Clause | Reads MusicXML and writes MIDI. | <https://github.com/cuthbertLab/music21> |
| PySide6, Shiboken, and Qt 6.12.0 | LGPL and GPL options vary by component | Desktop interface and preview playback. | [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html), [Qt 6.12.0 source](https://download.qt.io/official_releases/qt/6.12/6.12.0/) |
| OpenCV (`opencv-python`) | Apache-2.0 with bundled third-party notices | Preprocesses scores and helps verify visual features. | <https://github.com/opencv/opencv-python> |
| NumPy | BSD-3-Clause with bundled third-party notices | Provides arrays for image analysis and preview audio. | <https://github.com/numpy/numpy> |
| Pillow | MIT-CMU | Image loading and processing dependency. | <https://github.com/python-pillow/Pillow> |
| pypdf | BSD-3-Clause | Reorders and rotates selected PDF pages without rasterizing them. | <https://github.com/py-pdf/pypdf> |
| pypdfium2 / PDFium | BSD-3-Clause, Apache-2.0, and dependency licenses | Renders PDF pages for previews and recognition. | <https://github.com/pypdfium2-team/pypdfium2> |
| tesserocr / Tesseract and `tessdata_fast` 4.1.0 | MIT for tesserocr, Apache-2.0 for Tesseract and its language data, native dependency notices included | OCR for selected markings. The installer includes English language data. | [tesserocr](https://github.com/sirfz/tesserocr), [Tesseract](https://github.com/tesseract-ocr/tesseract), [language data](https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0) |
| PyTorch | BSD-3-Clause for PyTorch, with separately licensed components | Runs the notehead classifier. | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| CPython 3.14.5 | Python Software Foundation License and bundled notices | Python runtime for the Windows app. | [Release and source](https://www.python.org/downloads/release/python-3145/) |
| OpenJDK 25.0.3 | GPL-2.0 with Classpath Exception where applicable, with module-specific notices | Java runtime bundled with Audiveris. | [OpenJDK source](https://github.com/openjdk/jdk25u/tree/jdk-25.0.3-ga) |

## Windows 0.1.0 distribution

The installer includes `WINDOWS-NOTICES.md`, `PYTHON-COMPONENTS.tsv`, the
project's `LICENSE`, and the `licenses/` directory containing the Audiveris AGPL
text, the Qt GPL and LGPL texts, and other third-party notices. The Java
runtime also includes its notices in `Audiveris/runtime/legal/`.

Keep the two corresponding source archives alongside the installer on
[GitHub Releases](https://github.com/jee123123/OSS/releases).

- `Score2MIDI-0.1.0-source.zip` contains the Score2MIDI app and build scripts.
- `audiveris-5.11.0-source.zip` contains the Audiveris source at tag `5.11.0`.

`WINDOWS-NOTICES.md` gives the matching Qt and Qt for Python source locations
and explains how to replace the shared Qt libraries with compatible builds.
