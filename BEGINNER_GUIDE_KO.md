# 웨이퍼 결함 분류 프로젝트 설명서

이 문서는 이 프로젝트를 처음 보는 사람, 특히 반도체와 머신러닝 둘 다 익숙하지 않은 사람을 위한 설명서입니다.

목표는 두 가지입니다.

1. 이 프로젝트가 정확히 무엇을 했는지 이해하기
2. 초보 발표자도 이 내용을 자신의 말로 설명할 수 있게 만들기

## 1. 이 프로젝트를 한 줄로 설명하면

이 프로젝트는 웨이퍼 맵 이미지를 보고 결함 패턴을 8가지 중 하나로 분류하는 시스템을 만드는 작업입니다.

여기서 가장 중요한 점은 단순히 분류 정확도를 높이는 것이 아니라, 데이터 누수를 막으면서 믿을 수 있는 성능을 측정했다는 것입니다.

## 2. 먼저, 웨이퍼 맵이 무엇인가

웨이퍼는 반도체 칩을 만들기 위한 원형 판입니다.

웨이퍼 위에는 작은 칸들이 매우 많이 있고, 각 칸은 정상일 수도 있고 불량일 수도 있습니다.
검사 결과를 2차원 지도처럼 표현한 것이 `wafer map`입니다.

쉽게 생각하면 다음과 같습니다.

- 웨이퍼: 큰 원판
- die: 원판 위의 작은 칸
- wafer map: 어느 칸이 정상인지, 어느 칸이 불량인지 표시한 지도

즉, 이 프로젝트는 "불량이 있는가 없는가"를 보는 것이 아니라, 이미 결함이 있는 웨이퍼에 대해 "어떤 종류의 결함 패턴인가"를 분류하는 프로젝트입니다.

## 3. 이번 프로젝트에서 분류한 결함 클래스

메인 벤치마크는 아래 8개 클래스만 사용합니다.

- `Center`
- `Donut`
- `Edge-Loc`
- `Edge-Ring`
- `Loc`
- `Random`
- `Scratch`
- `Near-full`

중요한 점은 `none`과 빈 라벨, 그리고 라벨이 없는 샘플은 메인 분류기에서 제외했다는 것입니다.

## 4. 왜 `none`과 빈 라벨을 빼야 하나

이 부분은 발표에서 꼭 설명해야 합니다.

데이터에는 결함이 없는 `none` 샘플과 라벨이 비어 있는 샘플이 많이 있습니다.
이것들을 함께 넣으면 문제가 쉬워집니다.

왜냐하면 결함이 없는 웨이퍼는 결함이 있는 웨이퍼와 너무 다르기 때문입니다.
그러면 모델은 "복잡한 결함 패턴 구분"보다 "정상인가 아닌가"를 더 쉽게 배워버릴 수 있습니다.

이 경우 숫자는 높아 보일 수 있지만, 실제로 중요한 결함 종류 구분 성능은 과장될 수 있습니다.

그래서 이번 프로젝트는 오직 8개 결함 클래스만 남겨서 더 정직하게 평가했습니다.

## 5. 가장 중요한 개념: 데이터 누수

이 프로젝트에서 제일 중요한 단어는 `leakage`, 즉 데이터 누수입니다.

데이터 누수는 쉽게 말해 시험 전에 문제를 미리 본 것과 비슷합니다.
모델이 진짜 실력을 배운 것이 아니라, 시험 데이터의 분위기를 미리 익혀서 점수를 높이는 상황입니다.

이 데이터에서 특히 중요한 컬럼은 `lotName`입니다.

`lotName`은 같은 제조 배치라고 생각하면 됩니다.
같은 lot에 속한 웨이퍼들은 서로 비슷할 가능성이 있습니다.

만약 같은 lot의 웨이퍼 일부가 train에 들어가고, 나머지가 test에 들어가면 문제가 생깁니다.
모델이 결함 패턴을 배운 것이 아니라 같은 lot의 특징을 외워서 test를 맞출 수 있기 때문입니다.

그래서 이번 프로젝트는 랜덤하게 wafer 단위로 나누지 않고, `lotName` 기준으로 묶어서 split을 만들었습니다.

즉:

- 같은 lot은 오직 train 또는 val 또는 test 중 하나에만 속함
- train과 test 사이에 같은 lot이 섞이지 않음

이 점이 이 프로젝트를 믿을 수 있게 만드는 핵심입니다.

실제로 저장된 전처리 요약 파일 `artifacts/processed/preprocess_summary.json`을 보면 lot overlap이 모두 0입니다.

## 6. 전체 파이프라인 흐름

전체 작업은 아래 순서로 진행됩니다.

1. 원본 `LSWMD.pkl`을 읽는다
2. 8개 결함 클래스만 남긴다
3. 샘플 ID와 메타데이터를 만든다
4. `lotName` 기준으로 train, val, test를 나눈다
5. wafer map을 CNN이 읽을 수 있는 텐서로 바꾼다
6. 사람이 해석 가능한 geometry feature도 추출한다
7. 여러 모델을 학습한다
8. 성능을 비교하고 최종 모델을 선택한다
9. 결과 표, confusion matrix, 예측 파일, 모델 체크포인트를 저장한다

이 구조 덕분에 실험이 재현 가능하고, 나중에 누가 다시 돌려도 같은 흐름으로 검증할 수 있습니다.

## 7. 텐서 입력은 왜 4채널인가

처음에는 wafer map을 단순한 이미지처럼 넣을 수 있습니다.
하지만 이렇게 하면 중심과 가장자리 같은 공간적 의미가 충분히 드러나지 않을 수 있습니다.

그래서 최종 입력은 아래 4채널로 구성했습니다.

- `valid_mask`
  - 웨이퍼 내부의 유효한 위치를 나타냄
- `defect_mask`
  - 실제 결함이 있는 위치를 나타냄
- `edge_distance`
  - 각 위치가 가장자리에서 얼마나 떨어졌는지 나타냄
- `center_distance`
  - 각 위치가 중심에서 얼마나 떨어졌는지 나타냄

이 채널들이 중요한 이유는 클래스마다 공간적 의미가 다르기 때문입니다.

- `Center`: 중심 쪽 패턴이 중요함
- `Edge-Loc`: 가장자리 근처에 국소적으로 결함이 생김
- `Edge-Ring`: 가장자리 주변을 띠처럼 둘러싸는 패턴

즉, 단순히 불량 픽셀 위치만 보는 것이 아니라, 그 위치가 웨이퍼 안에서 어디인지도 모델에 알려준 것입니다.

## 8. 왜 handcrafted feature를 따로 만들었나

딥러닝만 사용해도 되지 않느냐는 질문을 받을 수 있습니다.
하지만 wafer defect는 단순한 자연 이미지 분류와 다릅니다.

이 분야에서는 다음과 같은 규칙이 중요합니다.

- 결함이 중심에 가까운가
- 결함이 가장자리에 가까운가
- 결함이 한 군데에 뭉쳐 있는가
- 띠 모양인가
- 점처럼 퍼져 있는가
- 선처럼 길게 이어져 있는가

이런 정보는 사람이 설명할 수 있는 기하학 정보이고, 트리 기반 모델이 잘 활용합니다.

그래서 별도의 feature를 만들었습니다.

예를 들면:

- 결함 픽셀 비율
- 반경 분포
- edge distance 통계
- connected component 개수
- 가장 큰 component의 비율
- 방향성
- sector, ring 히스토그램

## 9. 왜 `Scratch`를 위해 skeleton feature를 추가했나

`Scratch`는 이름 그대로 긁힌 선처럼 보이는 결함입니다.
즉, 선형 구조가 핵심입니다.

그래서 프로젝트 후반에 `Scratch`를 더 잘 잡기 위해 skeleton 기반 피처를 추가했습니다.

대표 예시는 다음과 같습니다.

- `skeleton_ratio`
- `skeleton_fill_ratio`
- `skeleton_endpoints_ratio`
- `skeleton_branchpoints_ratio`
- `skeleton_orientation_entropy`

이 피처들은 "이 결함이 얼마나 선처럼 생겼는가"를 수치로 표현합니다.

쉽게 말하면:

- 점처럼 뭉친 결함은 `Scratch`와 다름
- 길게 이어진 선은 `Scratch`일 가능성이 높음

이 때문에 `Scratch` 재현율이 눈에 띄게 좋아졌습니다.

## 10. 사용한 모델 4개

이번 프로젝트는 최소 4개 모델을 비교합니다.

### 10-1. RandomForest

여러 개의 의사결정나무가 투표해서 결론을 내리는 모델입니다.
tabular feature에 강하고 baseline으로 매우 안정적입니다.

### 10-2. ExtraTrees

RandomForest와 비슷하지만 더 무작위성이 강한 트리 모델입니다.
어떤 클래스에서는 경계를 더 잘 나눌 수 있습니다.

### 10-3. SmallCNN64OOF

64x64 텐서로 변환된 wafer map을 이미지처럼 보고 학습하는 작은 CNN입니다.
공간 패턴을 직접 배운다는 장점이 있습니다.

### 10-4. HybridRandomForestOOF

최종 선택 모델입니다.

이 모델은 아래 두 정보를 합칩니다.

- handcrafted feature
- CNN이 만든 OOF 확률

즉, 사람이 만든 구조적 설명과 이미지 모델의 감각을 동시에 사용하는 모델입니다.

## 11. OOF가 무엇인가

초보자가 제일 헷갈리는 부분이라 쉽게 설명합니다.

하이브리드 모델은 CNN의 예측 결과를 입력으로 사용합니다.
그런데 train 데이터에 대해 "자기 자신을 보고 학습한 CNN의 train 예측"을 그대로 쓰면 너무 낙관적일 수 있습니다.

그래서 `OOF`, 즉 `out-of-fold` 방식을 사용했습니다.

방법은 간단합니다.

1. train 데이터를 여러 fold로 나눈다
2. 어떤 fold를 예측할 때는 그 fold를 제외한 나머지로 CNN을 학습한다
3. 이렇게 얻은 예측만 모아서 train용 CNN 확률을 만든다

이렇게 하면 각 train 샘플은 "자기 자신을 보지 않은 CNN"의 예측을 받게 됩니다.

즉, 더 엄격하고 더 믿을 수 있습니다.

## 12. 최종 성능

최종 테스트 결과는 아래와 같습니다.

- `HybridRandomForestOOF`
  - accuracy `0.9248`
  - macro F1 `0.9022`
- `RandomForest`
  - accuracy `0.8996`
  - macro F1 `0.8727`
- `ExtraTrees`
  - accuracy `0.8965`
  - macro F1 `0.8539`
- `SmallCNN64OOF`
  - accuracy `0.7878`
  - macro F1 `0.6664`

이 결과는 `reports/experiment_results.csv`에 저장되어 있습니다.

## 13. accuracy와 macro F1은 무엇이 다른가

이 부분도 발표자가 꼭 이해해야 합니다.

### accuracy

전체 샘플 중 맞춘 비율입니다.

### macro F1

각 클래스를 비교적 공정하게 평가하는 지표입니다.
클래스별 F1을 구한 뒤 평균을 내므로, 샘플 수가 적은 클래스도 무시되지 않습니다.

이번 프로젝트는 클래스 수가 불균형하기 때문에 accuracy만 보면 오해할 수 있습니다.
그래서 macro F1도 함께 봐야 합니다.

## 14. 클래스별로 무엇이 좋아졌는가

### `Scratch`

- RandomForest recall: `0.605`
- HybridRandomForestOOF recall: `0.761`

왜 좋아졌나:

- 선형 구조를 표현하는 skeleton feature가 추가됨
- CNN 확률이 함께 들어가면서 `Loc`, `Edge-Loc`과의 혼동이 줄어듦

### `Loc`

- RandomForest recall: `0.766`
- HybridRandomForestOOF recall: `0.815`

왜 좋아졌나:

- center distance
- centroid 관련 feature
- radial feature

즉, "작은 결함이 어디에 생겼는가"를 더 잘 표현하게 됨

### `Edge-Loc`

- RandomForest recall: `0.878`
- HybridRandomForestOOF recall: `0.905`

왜 좋아졌나:

- 가장자리와의 거리 정보가 추가됨
- `Edge-Ring`과의 혼동을 줄이는 데 도움을 줌

다만 솔직하게 말하면, `Edge-Loc` 단일 recall 최고치는 어떤 경우 `ExtraTrees` 쪽이 더 높을 수 있습니다.
즉, 최종 하이브리드는 모든 클래스에서 무조건 최고라기보다, 전체 균형이 가장 좋은 모델입니다.

## 15. 왜 CNN 단독은 최종 모델이 아니었나

많은 사람은 딥러닝이 항상 제일 좋을 것이라고 생각합니다.
하지만 이번 프로젝트에서는 그렇지 않았습니다.

이유는 wafer defect가 단순 이미지 문제가 아니라, 기하학적 규칙이 매우 중요한 문제이기 때문입니다.

CNN은 공간 패턴은 잘 보지만, 중심과의 거리, component 구조, 선형성 같은 정보를 항상 가장 잘 활용하는 것은 아닙니다.
반면 트리 모델은 이런 구조화된 feature를 매우 잘 사용합니다.

그래서 최종적으로는 CNN 단독보다 하이브리드가 더 좋았습니다.

쉽게 말하면:

- CNN은 "눈" 역할
- handcrafted feature는 "설명 가능한 규칙" 역할
- 하이브리드는 둘을 합친 모델

## 16. 왜 이전의 더 높은 accuracy를 최종으로 쓰지 않았나

프로젝트 중간에는 더 높은 accuracy가 나온 하이브리드도 있었습니다.
하지만 그 방식은 train 쪽에서 더 낙관적인 stacking이어서 최종 신뢰 기준으로 선택하지 않았습니다.

최종 버전은 OOF 방식으로 더 엄격하게 만들었고, 그래서 숫자는 조금 내려가도 더 믿을 수 있습니다.

이건 발표에서 매우 중요한 포인트입니다.

정리하면:

- 더 높은 숫자보다
- 더 신뢰할 수 있는 평가 방식이 중요함

## 17. 저장된 주요 파일

### 전처리 산출물

- `artifacts/processed/metadata.csv`
- `artifacts/processed/images_64.npz`
- `artifacts/processed/tabular_features.npz`
- `artifacts/processed/preprocess_summary.json`

### 모델

- `artifacts/models/random_forest.joblib`
- `artifacts/models/extra_trees.joblib`
- `artifacts/models/hybrid_random_forest.joblib`
- `artifacts/models/small_cnn_oof/`

### 보고서

- `reports/experiment_results.csv`
- `reports/selection_summary.json`
- `reports/summary.md`
- `reports/confusion_matrix_hybrid_test.png`

## 18. 초보 발표자를 위한 1분 발표 대본

아래 문장은 거의 그대로 읽어도 됩니다.

"이 프로젝트는 반도체 wafer map에서 결함 패턴을 8가지 클래스로 분류하는 작업입니다. 중요한 점은 데이터 누수를 막기 위해 같은 제조 lot이 train과 test에 동시에 들어가지 않도록 lot 기반 split을 사용했다는 것입니다. 입력은 wafer map을 4채널 이미지 텐서로 변환한 정보와, 결함의 위치와 모양을 설명하는 handcrafted feature를 함께 사용했습니다. RandomForest, ExtraTrees, CNN, 하이브리드 모델을 비교했고, 최종적으로 OOF 기반 HybridRandomForest가 테스트 accuracy 92.48%, macro F1 0.902를 기록했습니다. 특히 Scratch, Loc, Edge-Loc 같은 중요한 클래스에서 균형 있는 개선을 보였습니다."

## 19. 발표 중 나올 수 있는 질문과 쉬운 답변

### Q1. 왜 `none`을 빼셨나요

정상 패턴까지 같이 넣으면 문제가 쉬워져서 결함 종류 분류 성능이 과장될 수 있기 때문입니다.
이번 프로젝트는 결함 종류 구분 자체에 집중했습니다.

### Q2. 왜 lot 기준 split이 중요한가요

같은 제조 배치의 wafer는 서로 비슷할 수 있어서, train과 test에 같이 들어가면 모델이 진짜 패턴이 아니라 배치 특성을 외울 수 있기 때문입니다.

### Q3. 왜 CNN만 쓰지 않았나요

wafer defect는 위치, 반경, 가장자리 거리, 선형성 같은 구조적 정보가 중요해서, handcrafted feature와 함께 쓰는 것이 더 강력했습니다.

### Q4. 왜 OOF를 썼나요

하이브리드 모델에서 train 데이터에 대한 CNN 예측이 너무 낙관적이지 않도록 만들기 위해서입니다.
OOF는 더 엄격하고 신뢰할 수 있습니다.

### Q5. 어떤 클래스가 가장 어려웠나요

샘플 수가 적은 `Donut`, `Near-full`이 여전히 어렵고, `Scratch`는 선형 구조를 잘 잡아야 해서 별도 feature 개선이 필요했습니다.

## 20. 이 프로젝트를 제대로 이해했다는 뜻

아래 내용을 자기 말로 설명할 수 있으면 이해한 것입니다.

- 왜 8개 클래스만 사용했는가
- 왜 `lotName` 기준 split을 했는가
- 왜 이미지 텐서와 handcrafted feature를 함께 썼는가
- 왜 `Scratch`에 skeleton feature가 중요했는가
- 왜 accuracy만 보지 않고 macro F1도 봐야 하는가
- 왜 OOF 하이브리드가 더 믿을 만한가

## 21. 마지막 요약

이 프로젝트의 본질은 다음 문장으로 정리할 수 있습니다.

이 프로젝트는 웨이퍼 결함 패턴을 분류하는 머신러닝 시스템을 만들었고, 특히 데이터 누수를 막는 엄격한 평가 설계를 적용했으며, 이미지 기반 정보와 기하학적 특징을 결합해 최종적으로 신뢰할 수 있는 성능을 얻었다.
