# Score2MIDI

PDF와 이미지 악보를 MIDI와 MusicXML로 변환하는 오픈소스 도구입니다. Audiveris로 악보를 판독하고 `music21`로 변환 결과를 생성합니다.

**프로젝트 라이선스** [MIT License](LICENSE) · **외부 구성 요소** [제3자 라이선스 및 출처](THIRD_PARTY_NOTICES.md)

## Windows에서 설치하기

1. [GitHub Releases](https://github.com/jee123123/OSS/releases)를 엽니다.
2. `v0.1.0`의 **Assets**에서 `Score2MIDI-0.1.0-Windows-x64-Setup.exe`를 받습니다.
3. 설치 파일을 실행한 뒤 시작 메뉴에서 **Score2MIDI**를 엽니다.

Windows x64용입니다. Python, Java, Audiveris가 설치 파일에 포함되어 있습니다.

## 악보 변환하기

1. PDF 한 개 또는 이미지 여러 장을 악보 목록에 끌어다 놓습니다. **악보 추가** 버튼으로 파일을 고를 수도 있습니다.
2. PDF는 페이지별로 펼쳐집니다. 원본과 전처리 미리보기를 확인하고, 페이지 순서를 바꾸거나 필요 없는 페이지를 삭제하거나 90도 회전할 수 있습니다.
3. **변환 시작**을 누릅니다. 설치본은 기본적으로 `문서/Score2MIDI`에 피아노 MIDI와 MusicXML을 저장합니다. **저장 폴더 선택**으로 경로를 바꿀 수 있습니다.

이미지는 PNG, JPG, JPEG, TIF, TIFF를 지원합니다. 한 번의 변환에는 PDF 한 개 또는 이미지 여러 장을 사용합니다.

## 변환 시연

8분쉼표와 빔으로 연결된 짧은 음표가 들어 있는 자작 샘플을 변환한 화면입니다. 같은 악보를 앱에 넣어 따라 해 볼 수 있습니다.

[샘플 악보](tests/recognition_scores/02-eighth-rest-and-beams.png) · [변환 결과 MIDI](docs/demo-score.mid)

**악보 추가 및 미리보기**

![샘플 악보를 추가한 뒤 원본과 전처리 미리보기를 확인하는 화면](docs/demo-input.png)

**변환 결과와 문제 마디 검토**

![변환된 MIDI와 MusicXML을 열고 문제 마디와 보고서를 검토하는 화면](docs/demo-result.png)

## 변환 결과 검토하기

1. 문제 마디 목록에서 마디를 선택하고 **선택 마디 듣기**로 확인합니다.
2. **선택 마디 400DPI 재인식**을 시도하거나, **음표·박자 수정**에서 계이름, 시작 위치, 길이를 직접 수정합니다.
3. 마디별 수정 내용을 보관한 뒤 **전체 수정본 저장**을 눌러 MIDI와 MusicXML로 내보냅니다.

결과 화면에서 **새 BPM으로 저장**으로 재생 속도를 바꾼 MIDI를 만들 수 있습니다. 내장 재생이 지원되지 않는 환경에서는 **MIDI 열기**를 눌러 시스템 기본 앱에서 재생할 수 있습니다.

## 작동 방식

1. Audiveris가 인쇄 악보 이미지를 판독합니다.
2. Audiveris가 MusicXML을 내보냅니다.
3. Score2MIDI가 보정된 MusicXML과 MIDI 파일을 함께 저장합니다.

PDF는 먼저 300 DPI로 인식합니다. 박자 위치 오류나 마지막 오선 누락 등을 확인할 때는 400 DPI 보조 인식을 추가할 수 있습니다.

인식 결과는 원본 악보의 품질과 표기 방식에 따라 달라질 수 있습니다. 특히 낮은 해상도나 흐린 이미지는 판독 결과가 부정확하거나 처리되지 않을 수 있습니다.

## 소스에서 실행하기

소스에서 실행하려면 Python 3.10 이상과 [Audiveris](https://github.com/Audiveris/audiveris)를 설치합니다.

### 설치

저장소의 `OSS_TermProject` 폴더에서 가상환경을 만들고 활성화한 다음 Score2MIDI를 설치합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

### GUI 실행

GUI와 내장 음표 인식 모델에 필요한 선택 의존성을 설치한 다음 실행합니다.

```powershell
python -m pip install -e ".[gui,ml]"
score2midi-gui
```

소스에서 GUI를 실행할 때는 **Audiveris 선택** 버튼으로 설치된 `Audiveris.exe`를 지정할 수 있습니다. 선택한 경로는 다음 실행에도 사용됩니다.

내장 PyTorch 모델은 자동으로 사용됩니다. 모델이 90% 이상 확신한 비음표 후보만 빔 복구에서 제외하며, 확신이 낮으면 기존 OpenCV 결과를 그대로 사용합니다. 모델이나 PyTorch를 불러오지 못해도 기존 방식으로 변환을 계속하고 세부 내용을 결과 `.txt` 파일에 기록합니다.

## 음표 인식 학습 데이터 만들기

검토가 끝난 MusicXML과 원본 악보를 이용해 음표 분류용 32x32 이미지와 `labels.csv`를 만들 수 있습니다. MusicXML의 오류도 라벨에 반영되므로 먼저 악보 편집기에서 MusicXML을 확인하세요.

```powershell
score2midi-build-dataset "score.pdf" "score.musicxml" "training_data"
```

결과 폴더의 `notehead`에는 MusicXML 음표와 위치가 일치하는 후보가 저장됩니다. 일치하지 않는 후보는 잘못된 음표를 비음표로 학습하는 일을 막기 위해 `review`에 따로 저장되므로, 모델 학습 전에 사람이 확인해야 합니다.

검토 GUI에서는 `1`을 누르면 음표, `2`를 누르면 비음표로 분류하며, `Space`로 건너뛰고 `Ctrl+Z`로 마지막 분류를 되돌릴 수 있습니다. 분류할 때마다 이미지 위치와 `labels.csv`가 즉시 저장됩니다.

빨간 상자는 판정할 후보의 중심을 표시합니다. 상자 중앙에 검거나 빈 타원형 음표 머리가 있으면 줄기와 오선이 함께 보이더라도 음표로 분류합니다. `비음표 다시 검토` 버튼으로 기존 비음표 라벨도 다시 확인할 수 있습니다.

이전 버전에서 만든 데이터셋에는 다음 명령으로 원본 악보 주변 이미지를 추가할 수 있습니다. 기존 라벨은 유지됩니다.

```powershell
python -m score2midi.ml_dataset "score.pdf" --add-context "training_data"
```

```powershell
python -m score2midi.dataset_reviewer "training_data"
```

검토된 `notehead`와 `other`가 각각 20개 이상이면 첫 PyTorch 분류 모델을 학습할 수 있습니다. 두 클래스의 개수가 다르면 적은 클래스에 맞춰 균형 있게 사용하며, 일부 데이터는 검증용으로 자동 분리됩니다.

```powershell
python -m score2midi.note_classifier "training_data" "models/notehead.pt"
```

한 악보에서 만든 소량의 데이터로 얻은 검증 정확도는 참고용입니다. 실제 변환에 연결하기 전 여러 악보로 학습하고, 학습에 사용하지 않은 악보에서도 성능을 확인해야 합니다.

학습 모델은 검토 GUI에서 추천 용도로 사용할 수 있습니다. 추천은 자동 저장되지 않으며, 화면을 확인한 뒤 맞으면 `Enter`로 적용합니다.

```powershell
python -m score2midi.dataset_reviewer "training_data" --model "models/notehead.pt"
```

## 명령줄 사용

Windows에서 Audiveris를 기본 경로에 설치했다면 아래처럼 실행합니다.

```powershell
score2midi path\to\score.png outputs\score.mid --audiveris "C:\Program Files\Audiveris\Audiveris.exe"
```

명령행에서도 내장 모델이 자동으로 사용됩니다. 개발 중 다른 모델을 시험할 때만 `--note-model`을 지정합니다.

```powershell
score2midi path\to\score.pdf outputs\score.mid --audiveris "C:\Program Files\Audiveris\Audiveris.exe" --note-model models\notehead.pt
```

Audiveris가 다른 위치에 설치되어 있으면 `--audiveris` 뒤에 해당 실행 파일 경로를 지정합니다. 입력 악보와 생성된 MIDI는 권리를 확인한 뒤 사용·배포하세요.

## 샘플 악보

저작권과 배포 허가가 확인되지 않은 악보 이미지는 저장소에 포함하지 않습니다. 시험하려면 사용 권한이 있거나 배포가 허용된 악보 이미지를 `samples` 폴더에 직접 넣어 사용하세요. `samples`와 `outputs`의 내용은 `.gitignore`에 따라 Git에 추가되지 않습니다.

## 악보 인식 정확도 비교

프로젝트 폴더에서 아래 명령을 실행하면 `tests/recognition_scores`의 자작 피아노 악보 3개를 음높이 보정을 끄고 한 번, 켜고 한 번 변환합니다.

```powershell
python -m score2midi.recognition_check --audiveris "C:\Program Files\Audiveris\Audiveris.exe"
```

`outputs/recognition-check.txt`에서 저장된 MusicXML의 음높이, 시작 위치, 길이를 정답과 비교한 결과를 확인할 수 있습니다. 차이가 나면 마디와 손을 표시합니다. 4분음표를 1박으로 세며 시작 위치는 각 마디의 첫 박에서 0입니다. MIDI의 반복음이 따로 들리도록 두는 짧은 간격도 정답에 반영합니다.

`내보낸 MIDI 검사`는 실제 MIDI 파일의 건반 누름과 뗌을 비교합니다. 정답 악보의 마디 경계를 기준으로 시작 위치를 표시하므로, 마디 끝 음이 누락됐거나 다음 마디에서 한 손이 밀린 경우도 확인할 수 있습니다. 앞 음을 떼기 전에 같은 음을 다시 누르거나, 누름·뗌이 짝을 이루지 않은 경우도 표시합니다.

각 악보의 1마디에는 정답, Audiveris 최초 인식, Score2MIDI 최종 결과를 시작 위치별로 비교하는 표도 표시됩니다. 표에는 음표와 쉼표가 모두 포함되며, 최종 열은 음높이 보정을 켠 변환 결과입니다. 아래 명령으로 8분쉼표와 16분음표 샘플만 검사할 수 있습니다. 다른 마디를 확인하려면 `--measure`에 마디 번호를 지정하세요.

```powershell
python -m score2midi.recognition_check --audiveris "C:\Program Files\Audiveris\Audiveris.exe" --sample 02-eighth-rest-and-beams --measure 1
```

다른 악보로 비교하려면 같은 이름의 PNG와 정답 MusicXML을 한 폴더에 두고 `--fixtures`에 그 폴더를 지정하세요. 보고서 경로는 `--output`으로 바꿀 수 있습니다. 기본 샘플은 높은음자리표·낮은음자리표와 임시표, 8분쉼표와 빔으로 묶인 16분음표, 3/8·6/8 박자 전환과 연타를 확인합니다.

## 라이선스

이 저장소의 Score2MIDI 코드는 MIT License로 배포합니다. 자세한 내용은 [LICENSE](LICENSE)를 확인하세요.

Windows 설치본에는 Audiveris 5.11.0(GNU AGPL-3.0)이 별도 프로그램으로 포함됩니다. PySide6·Qt와 다른 외부 라이브러리에도 각 구성 요소의 라이선스가 적용됩니다. 외부 구성 요소가 맡는 역할과 원본 프로젝트 링크는 [제3자 고지](THIRD_PARTY_NOTICES.md)에 정리했습니다.

설치 폴더의 `WINDOWS-NOTICES.md`와 `licenses/`에서 배포본의 라이선스 원문과 소스 위치를 확인할 수 있습니다. `Score2MIDI-0.1.0-source.zip`과 `audiveris-5.11.0-source.zip`은 각각 설치본에 대응하는 Score2MIDI 및 Audiveris 소스입니다. 설치 파일과 함께 두 소스 파일을 제공하는 위치는 [GitHub Releases](https://github.com/jee123123/OSS/releases)입니다.

