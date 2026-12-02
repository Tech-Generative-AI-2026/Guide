# 기말프로젝트: Tiny Synthetic Language Modeling

## 공지 (2026-12-03)

- 12/03 리더보드부터 최종 평가까지 hidden train/val/test는 공개 데이터와 형식과 줄 수만 같고, 키와 변환 규칙의 세부는 다를 수 있습니다.
- 이유: 이 과제는 공개 데이터의 변환 규칙에 맞춘 설계가 아니라 **일반적인 언어모델 연구 능력**(학습 방법, 모델 구조, 최적화)을 평가합니다. 그런데 키만 바꾸는 방식으로는 공개 데이터의 규칙 구조에 맞춘 설계가 여전히 통해서, 처음 보는 규칙의 데이터에서도 잘 배우는 학습 방법이 높은 점수를 받도록 최종 데이터를 만듭니다. 이 변경은 이 README의 연구 목표에 맞게 올바른 방향으로 연구해 온 학생이 불이익을 받지 않도록 하기 위한 것입니다. 이전 README의 "hidden train은 공개 train과 같은 방식이고 키만 다르다"는 안내는 이 공지로 바뀝니다.
- 성적에 들어가는 것은 12/10 공개하는 최종 리더보드뿐입니다. 주간 리더보드는 참고용이니, 마지막까지 과제 목표인 언어모델 연구에 맞는 방식으로 최선을 다해 주기 바랍니다.

## 1. 일정

- 매주 수요일 13:00 KST에 push된 마지막 commit을 채점하고 목요일 09:30 KST에 `LEADERBOARD.md`를 갱신합니다. 기간 중에는 public split 점수만 공개합니다.
- **마감은 2026-12-09(수) 08:30 KST**이며 이때 push 권한을 회수합니다. 그날 13:00에 최종 평가하고 2026-12-10(목) 09:30에 private split 최종 순위를 공개합니다.
- 기말프로젝트 기간에는 주간 실습과 Discord 서술형 평가가 없습니다.

## 2. 목표

작은 언어모델(300,000 parameter 이하)의 **학습 방법을 연구해 성능을 올리는 것**입니다. 교수자 PC가 제출한 학습 코드로 공개하지 않은 데이터에서 모델을 처음부터 다시 학습해 처음 보는 문제로 평가하므로, 특정 데이터나 변환 규칙에 맞춘 설계가 아니라 데이터에서 잘 배우는 학습 방법이 높은 점수를 받습니다.

연구는 baseline 실행 → 가설(토큰화, 학습 목표, depth·width, 위치 정보, optimizer, curriculum 등) → 한 번에 한 가지만 바꾼 통제 비교 → README에 결과와 실패한 시도 해석 순서로 합니다.

## 3. 용어

- **평문**: 교수자가 만든 짧은 영어 문제와 답. 공개하지 않습니다.
- **암호문**: 평문을 비공개 규칙으로 바꾼 문자열. 주어지는 데이터는 모두 암호문입니다.
- **해독**: 교수자 채점기가 암호문 답을 평문으로 되돌리는 과정. 학생 코드는 관여하지 않습니다.
- **hidden train/val/test**: 재학습 평가에 쓰는 비공개 학습·개발·시험 데이터.

## 4. 주어진 것

| 경로 | 내용 |
|---|---|
| `data/level5/train.txt`, `val.txt` | 공개 데이터 1,800줄, 180줄. 한 줄 형식은 `암호문 문제<SEP>암호문 답<EOS>` |
| `submission/model.py` | baseline GPT. `build_model(config)`, `forward(idx)` 제공 |
| `submission/tokenizer.py` | 문자 단위 토크나이저. `encode`, `decode`, `SEP_ID`, `EOS_ID` 제공 |
| `submission/config.json` | 모델 하이퍼파라미터 |
| `submission/train.py` | baseline 학습 코드. `--data`, `--out`, `--seed`를 받음 |
| `submission/train_config.json` | 학습 하이퍼파라미터. `train.py`가 읽음 |
| `train.py` | `submission/train.py`를 기본값으로 실행하는 바로가기 |
| `dev_score.py` | 개발 점수. val 암호문 답의 완전 일치 비율 |
| `requirements.txt` | 허용 패키지 (`torch==2.8.0`) |

- `<SEP>`와 `<EOS>`는 암호화하지 않는 예약 문자열입니다.
- 모델은 `암호문 문제<SEP>`를 입력받아 답을 한 토큰씩 생성하고 `<EOS>`에서 멈춥니다.
- hidden test 문제와 답은 공개 데이터보다 길 수 있으니 `block_size`에 여유를 둡니다(baseline 96).

**예제 (설명용 가짜 규칙: 알파벳은 다음 글자로, 공백은 `·`로)**

| 단계 | 내용 |
|---|---|
| 평문 (볼 수 없음) | `sky color ?` → `blue` |
| train 한 줄 | `tlz·dpmps·?<SEP>cmvf<EOS>` |
| 모델 입력 → 생성 | `tlz·dpmps·?<SEP>` → `cmvf<EOS>` |
| 채점기 해독 | `blue` → 정답, 10점 |

## 5. 실행

```bash
pip install -r requirements.txt
python train.py       # baseline 학습
python dev_score.py   # 개발 점수
python submission/train.py --data data --out /tmp/retrain_out --seed 0   # 재학습 평가와 같은 실행
```

## 6. 제출

본인 저장소 `Tech-Generative-AI-2026/<GitHub ID>_<번호>`의 `FinalProject/submission/`에 아래 7개를 두고 `main`에 push합니다. 경로가 다르면 미제출입니다.

```text
FinalProject/submission/
  model.py, tokenizer.py, config.json   # 모델, 토크나이저, 하이퍼파라미터
  train.py, train_config.json           # 학습 코드와 학습 하이퍼파라미터
  checkpoint.pt                         # 이 train.py로 공개 데이터에서 학습한 state_dict (재현성 확인용)
  README.md                             # 가설, 구조, 통제 비교 결과, 실패한 시도
```

- 학습 코드가 쓰는 보조 모듈은 `submission/` 바로 아래 `.py`로 둡니다(파일마다 50KB 이하).
- `checkpoint.pt`는 `torch.save(model.state_dict(), ...)`로 저장하고 Git LFS 없이 commit합니다.
- push되지 않은 변경은 평가하지 않습니다.

## 7. 제약

- parameter 수(학습하지 않는 weight와 buffer 포함)는 **300,000 이하**입니다. 학습 중 만드는 모든 모델(teacher, 보조 모델 포함)도 각각 이 상한을 지킵니다.
- 외부 말뭉치, 외부 pretrained weight, 외부 API 출력, 300,000 parameter보다 큰 모델의 출력(distillation)은 쓸 수 없습니다.
- `requirements.txt` 밖의 패키지는 쓸 수 없습니다. `model.py`·`tokenizer.py`는 import할 때 파일 쓰기, 프로세스 실행, 외부 접속을 하지 않습니다.
- [train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch)(MIT)는 참고해 코드를 옮길 수 있습니다. 옮긴 부분은 README에 출처와 라이선스를 적고, 그 repo의 데이터·weight·패키지 import는 쓰지 않습니다.

## 8. 학습 규칙

- 학습 예는 `--data`로 받은 train/val 줄뿐입니다.
- 다음 코드는 넣지 않습니다.
  - train에 없는 새 문제와 답을 만드는 생성기, 암호문을 평문으로 바꾸는 해독기
  - 공개 데이터의 줄이나 거기서 만든 대응표·통계표
- 하이퍼파라미터는 모두 `train_config.json`에 두고 `train.py`가 읽습니다. 필수 키는 `epochs`(1~200 정수), `batch_size`(1~32 정수), `lr`입니다. 한 번에 GPU에 올리는 문제 수도 최대 32개입니다.
- epoch는 train 줄 전체를 한 번 쓰는 것입니다. 증강·반복으로 여러 번 쓰거나 모델을 여러 개 학습하면 그만큼 더해 세고, 합이 `epochs` 이하여야 합니다.
- 데이터에서 만든 토크나이저(기호 묶음)를 쓰면 `train.py`가 `--data`에서 다시 만들어 `--out/tokenizer.py`로 저장합니다.
- 줄 순서·비율, curriculum, regularization, loss 위치 등 학습 방법은 자유입니다.

## 9. 평가

1. 교수자 PC가 마지막 commit의 `submission/`을 내려받고 `train_config.json`을 검사합니다.
2. 네트워크가 끊긴 격리 환경(GTX 1080 Ti 11GB, torch 2.8.0)에서 `python /sub/train.py --data /data --out /out --seed <seed>`로 처음부터 학습합니다. 시간 상한은 **1,800초**입니다.
3. `/out`의 `checkpoint.pt`(있으면 `config.json`·`tokenizer.py`도)로 hidden test를 greedy decoding해 답을 생성합니다. `<EOS>` 또는 64토큰에서 멈춥니다.

**문제 점수 (10점 만점).** 해독한 답과 정답을 같은 위치의 단어끼리 비교합니다.

```text
문제 점수 = round(10 × 위치가 같은 일치 단어 수 / max(정답 단어 수, 모델 답 단어 수))
score = int(round(1000 × hidden test 문제 점수 평균))
```

예: 정답이 `cat dog fox`이면 `cat dog fox` 10점, `cat dog` 7점, `cat dog fox ant` 8점, `dog fox` 0점, 해독 불가 0점입니다.

**hidden loss.** 정답 암호문(`<EOS>` 포함)의 각 토큰에 모델이 준 확률 p로 `-ln p`를 더해 정답 글자 수로 나눈 값의 평균입니다. 낮을수록 정답을 확신한 것입니다.

**종합 순위.** score 순위와 hidden loss 순위의 평균이 작은 순입니다. 평균이 같으면 hidden loss 순위, 그다음 score 순위가 높은 쪽이 앞서고, 셋 다 같을 때만 공동 순위입니다.

**채점 불가.** 파일 누락, 소스 50KB 초과, parameter 상한 초과, `train_config.json` 오류·상한 초과, 학습·실행 오류, 1,800초 초과, 학습 후 `checkpoint.pt` 없음. leaderboard에 사유와 함께 표시합니다.

**확인.** 제출 `checkpoint.pt`와 재학습 결과의 차이가 크거나 상위권인 제출은 교수자가 학습 코드를 직접 확인합니다. 마감 후 문제별 평문, 정답, 모델 답, 점수 근거를 공개합니다.
