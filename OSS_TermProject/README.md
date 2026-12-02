# Score2MIDI

악보 이미지에서 MIDI와 MusicXML 파일을 만드는 오픈소스 도구입니다. Audiveris로 악보를 판독한 뒤, `music21`로 변환 결과를 생성합니다.

## 작동 방식

1. Audiveris가 인쇄 악보 이미지를 판독합니다.
2. Audiveris가 MusicXML을 내보냅니다.
3. Score2MIDI가 보정된 MusicXML과 MIDI 파일을 함께 저장합니다.

PDF는 먼저 300 DPI로 한 번 인식하며, 박자 위치 오류가 발견되거나 마지막 오선 보정이 필요한 경우에만 400 DPI 보조 인식을 한 번 추가합니다. 따라서 Audiveris는 최대 두 번 실행됩니다.

인식 결과는 원본 악보의 품질과 표기 방식에 따라 달라질 수 있습니다. 특히 낮은 해상도나 흐린 이미지는 판독 결과가 부정확하거나 처리되지 않을 수 있습니다.

## 준비물

- Python 3.10 이상
- [Audiveris](https://github.com/Audiveris/audiveris): 현재 명령줄 버전에서는 별도로 설치해야 합니다. 이 저장소에는 Audiveris 실행 파일이 포함되어 있지 않습니다.

## 설치

프로젝트 폴더에서 가상환경을 만들고 활성화한 다음 Score2MIDI를 설치합니다.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## GUI 실행

GUI 기능을 사용할 때는 선택 의존성을 설치한 다음 실행합니다. GUI는 다중 페이지 PDF 한 개를 페이지별 썸네일로 표시하며, 드래그나 버튼으로 순서를 변경하고 필요 없는 페이지를 삭제하거나 90도 회전할 수 있습니다. 선택한 페이지의 원본과 전처리 결과도 나란히 확인할 수 있습니다. 이미지 여러 장도 같은 방식으로 정리해 MIDI와 MusicXML 파일로 저장합니다. PDF와 이미지 파일은 함께 사용할 수 없습니다. 생성되는 MIDI의 악기 음색은 피아노로 지정됩니다. 변환 후 결과 화면에서 MIDI를 재생하고, 결과 파일과 폴더를 열거나 BPM을 바꾼 새 MIDI를 저장할 수 있습니다.

```powershell
python -m pip install -e ".[gui,ml]"
score2midi-gui
```

GUI를 처음 사용할 때 `Audiveris 선택` 버튼을 눌러 `Audiveris.exe`를 지정하세요. 선택한 경로는 사용자 설정에 저장되어 다음 실행부터 자동으로 사용됩니다. 아직 Audiveris를 포함한 설치 패키지는 제공하지 않습니다.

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

## 사용법

Windows에서 Audiveris를 기본 경로에 설치한 경우:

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

Audiveris와 Python 의존성은 각자의 라이선스로 배포됩니다. 구성 요소와 라이선스 정보는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리했습니다.

향후 Windows 데스크톱 배포판은 사용자가 Audiveris를 따로 설치하지 않아도 되도록 Audiveris를 별도 프로그램으로 함께 제공하는 방향으로 구성할 계획입니다. 현재는 설치 패키지가 제공되지 않으므로, 위 명령줄 사용법대로 Audiveris를 별도로 설치해야 합니다. Audiveris를 포함한 배포판을 만들 때는 포함한 정확한 버전, 해당 버전의 소스 코드와 라이선스 고지를 함께 제공합니다.

