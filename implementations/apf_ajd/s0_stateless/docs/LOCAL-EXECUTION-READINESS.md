# APF-AJD S0 로컬 실행 준비 현황

- 기준일: 2026-11-19
- 목적: 개인 컴퓨터에서 S0 개발과 단일 SWE-bench 태스크 실행을 준비하기 위한 구현 현황판
- 기준 명세: `S0-구현기준명세.md` v0.3

## 1. 현재 상태 요약

**현재는 end-to-end 실행 불가.** T1 결정론 도구, APF YAML, S0 workflow YAML/Jinja, AJD Jinja 템플릿, LLM 태스크 JSON/Jinja 및 응답 JSON Schema까지 작성됐다. 다만 이를 실행하는 CLI·DSL 로더/검증기, AJD 산출물 모델, Ollama 연결, 패치 게이트, 테스트 격리, SWE-bench 평가기는 아직 없다.

| 항목 | 상태 | 세부 내용 |
|---|---|---|
| APF/AJD 및 S0 워크플로우 | 명세 완료 | 세 직무, 공유 산출물, LLM 최대 2회, 결정론 검증 경계가 기준 명세에 기록됨 |
| Agentless 재사용 판정 | 완료 | 최소 재사용 지도 작성. 전체 LLM 파이프라인과 위험한 checkout/shell 실행은 제외 |
| T1 저장소 조사 | 초기 구현 | 파일 목록, 안전한 상대 경로 읽기, Python AST 분석 |
| T1 코드 스켈레톤 | 초기 구현 | 함수/클래스 본문을 축약하는 문맥 도구. 문맥 생성에만 사용 |
| 설치 가능한 Python 프로젝트 | 미구현 | `pyproject.toml`, 잠금/의존성 파일, CLI 없음 |
| AJD/공유 산출물 스키마 | 대부분 미구현 | LLM 태스크 요청 및 응답 JSON Schema는 작성. TaskSpec 등 업무 산출물 모델과 validator는 미구현 |
| S0 Maintainer 실행기 | 선언만 있음 | `workflow/s0.yaml` 및 `.yaml.j2`에 단계·실패 전이 선언. YAML/Jinja 로더와 실행기, accept/reject 로직은 미구현 |
| Localizer/Developer 직무 | 미구현 | 프롬프트, LLM 어댑터, 결과 검증 및 직무 흐름 미작성 |
| Ollama/Gemma 연결 | 미구현 | JSON/Jinja 요청 템플릿과 응답 스키마는 작성. 모델 태그, URL, 렌더러, 호출기, 출력 검증/로그는 미구현 |
| T2 패치 게이트 | 미구현 | diff 검증, 허용 경로 체크, 격리 worktree 적용 없음 |
| T3 테스트 실행 | 미구현 | 실행 제한, 원시 로그 저장, Developer 자체검증과 Maintainer 통합검증 분리 없음 |
| Docker/SWE-bench 평가 | 미구현 | 공식 harness 어댑터, 데이터셋/이미지 설정, 결과 수집기 없음 |
| 워크플로우/LLM DSL | 선언 파일 작성 | APF YAML, workflow YAML/Jinja, AJD Jinja, LLM JSON/Jinja 태스크와 응답 JSON Schema가 있음. 런타임 렌더·검증·연동은 미구현 |
| 단위/계약 검증 | 미실행 | 구현 검증을 수행하지 않았음 |

## 2. 지금 로컬에서 실행 가능한 코드

현재 `apf_ajd/substrate/`의 `repository.py`와 `ast_tools.py`는 Python 표준 라이브러리만 사용한다. `specs/`, `workflow/`, `llm_tasks/`의 YAML/Jinja/JSON 파일은 APF·AJD·실행 순서·LLM 입출력 계약을 선언하지만, 아직 렌더러·로더·검증기·런타임 바인더가 없다. 코드가 들어 있는 ZIP을 풀면 T1 모듈을 import할 수 있지만 CLI가 없어 결함수리 실행은 불가능하다.

필요 Python: **3.10 이상** (타입 표기와 표준 라이브러리 AST 기능 기준). 완전 실행용 환경 파일은 아직 없으므로 현재는 `pip install -r requirements.txt`를 실행하지 않는다. Agentless requirements에는 원격 LLM 클라이언트와 전체 실험 의존성이 포함돼 있어 S0에 그대로 넣지 않는다.

## 3. 로컬 컴퓨터에서 목표로 할 디렉터리

```text
apf-ajd-s0/
  pyproject.toml
  README.md
  .env.example                 # 비밀키 대신 로컬 Ollama endpoint와 모델 태그만
  config/s0.yaml
  apf_ajd/
    specs/
    core/
    agents/maintainer/
    agents/localizer/
    agents/developer/
    substrate/
    llm/
    eval/
  tests/
  runs/                         # 실행 로그·태스크 산출물, git 제외
```

실제 개발에서는 로컬 모델 주소·이름을 코드에 하드코딩하지 않고 `config/s0.yaml` 또는 환경변수로 둔다. 모델을 호출하기 전까지는 Ollama 관련 패키지 설치를 추가하지 않는다. 로컬 SWE-bench 검증 단계에는 Docker 실행환경이 필요하며, 설치/가용성은 별도로 확인해야 한다.

## 4. end-to-end 로컬 실행을 위한 구현 순서

### Milestone 1 — 개발 가능한 Python 패키지

- `pyproject.toml`과 개발용 의존성 최소 정의
- `python -m apf_ajd` 또는 콘솔 스크립트 진입점
- 설정 로더와 구조화 로그
- T1 도구의 입출력 모델을 명세 산출물과 연결

### Milestone 2 — AJD 계약과 데이터 공유

- Pydantic 또는 표준 dataclass 기반 모델 선택 및 고정
- 명세의 일곱 산출물과 공통 메타데이터 구현
- JSON 직렬화/역직렬화 및 schema version 처리
- 각 단계 사전조건/사후조건 검증기 구현

### Milestone 3 — 결정론 substrate

- 격리 git worktree 생성/정리와 base commit 고정
- `T2`: diff 형식/경로/WorkOrder 허용범위 검증 및 격리 적용
- `T3`: 문법 검사와 시간 제한이 있는 명령 실행, 결과·로그 저장
- SWE-bench 실행은 공식 harness 어댑터로 연결

### Milestone 4 — 로컬 LLM과 두 직무

- Ollama 어댑터와 고정 모델 설정
- 구조화 출력 파서, 호출 수/입출력 기록
- Localizer 1회 호출 및 근거 참조 검증
- Developer 1회 호출, diff 산출 및 자체 테스트

### Milestone 5 — Maintainer 통합과 단일 이슈 실행

- 결정론 S0 Controller를 Maintainer 내부에 구현
- 순차 위임과 실패/중단 전이를 명시적으로 구현
- 최종 패치·IntegrationReport·MaintainerDecision 출력
- 단일 SWE-bench 인스턴스로 로컬 end-to-end smoke 실행

### Milestone 6 — 벤치마크 준비

- SWE-bench Lite/Verified 데이터 어댑터와 Docker 환경 설정
- 반복 실행, 모델/프롬프트/commit 고정
- 해결률, 호출 수, 경과 시간, 테스트 결과 집계

## 5. 로컬 환경 설정 때 확정할 값

1. 운영체제와 Python 버전
2. Docker/Docker Desktop 사용 가능 여부와 자원 한도
3. Ollama 설치·실행 상태, 모델의 정확한 로컬 태그 및 컨텍스트 한도
4. 첫 실행 대상: 작은 샘플 저장소의 로컬 태스크 또는 SWE-bench Lite 단일 인스턴스
5. 테스트 기본 시간 제한 및 허용 명령 정책

이 값들은 APF/AJD 역할을 바꾸지 않고 실행 설정으로 저장한다.

## 6. 완료 기준

로컬 실행 준비가 완료되었다고 말하려면 다음 명령이 문서화되어 재현되어야 한다.

1. 가상환경 생성 및 개발 의존성 설치
2. 설정 파일로 로컬 LLM 연결 확인
3. 단일 이슈 TaskSpec 입력
4. Maintainer가 Localizer와 Developer를 정해진 순서로 실행
5. 격리 worktree 안에서 diff 적용 및 테스트 실행
6. `runs/<task_id>/`에 산출물·원시 로그·최종 결정 생성

현재는 위 절차가 구현되어 있지 않다. 워크플로우 DSL과 LLM 태스크 계약 파일은 마련됐으며, 먼저 이를 읽고 검증하는 런타임과 격리 substrate를 구현해야 LLM 호출을 연결할 수 있다.
