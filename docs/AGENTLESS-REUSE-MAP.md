# Agentless 결정론 코드 재사용 지도

Agentless 원본: 프로젝트 Library에 보관된 `Agentless-main.zip` (2026-11-18 제공본). 전체 저장소를 포크하거나 실행 파이프라인으로 감싸지 않는다. S0의 APF/AJD 계약에 필요한 알고리즘과 안정된 공개 인터페이스만 선별한다.

## 재사용 판정

| Agentless 파일/기능 | S0 대응 | 판정 | 이유 |
|---|---|---|---|
| `get_repo_structure/get_repo_structure.py::parse_python_file`, `create_structure` | APF `T1` / RepoSnapshot, Localizer Workplace | 로직 참고 후 표준 라이브러리로 재구현 | 저장소/AST 구조를 결정론적으로 제공. 원본은 파일별 예외를 출력만 하고, 저장소 전체 구조를 메모리에 적재함 |
| `agentless/util/compress_file.py::get_skeleton` | APF `T1` / Localizer context builder | 개념만 채택, 별도 구현 | 코드 본문 축약으로 제한된 문맥을 만듦. 원본 구현은 LibCST 의존 및 축약 의미 선택 필요 |
| `agentless/util/postprocess_data.py::check_syntax` | APF `T3` / Developer callback | 동작 참고 후 별도 구현 | AST 문법 검사 아이디어는 결정론적. 모듈 전체는 LLM 출력 후처리·임시 저장소와 결합 |
| `agentless/test/run_tests.py`의 SWE-bench harness 호출 | APF `T3` / Maintainer 통합검증 | 공식 `swebench.harness` 인터페이스에 후속 어댑터 작성 | Agentless 함수는 데이터셋 로딩, Docker 빌드, 결과 캐시, 멀티스레딩, 보고서 경로까지 한 함수에 결합 |
| `agentless/util/utils.py`의 JSON/JSONL I/O | 스키마 기반 산출물 저장 | 불필요한 의존 없이 최소 구현 | 단순 기능이며 기존 결과 파일 형식에 맞출 이유가 없음 |
| `agentless/fl/*`, `agentless/repair/repair.py`, reproduction-test 생성 | Localizer/Developer LLM 판단 | 제외 | 프롬프트, 다중 샘플, 원격 모델 API, 실험 파일 포맷 등 LLM 파이프라인과 결합 |
| `get_repo_structure.py::clone_repo`, `checkout_commit` | Workspace/Git 작업공간 | 제외 | 호출자의 저장소를 직접 checkout하고, 광범위한 예외를 출력으로 삼켜 호출자가 실패를 놓칠 수 있음. 별도 격리·명시적 결과 계약으로 새 구현 |
| `postprocess_data.py::fake_git_repo`, `lint_code` | Patch/Sandbox | 제외 | `shell=True`, 문자열 명령, 임시 디렉토리 정리 로직을 그대로 가져오지 않음 |

## S0 코드 기준

- `apf_ajd/substrate/ast_tools.py`: Agentless의 Python AST 구조 추출 아이디어를 표준 `ast` 기반으로 재구현한다. 파일 변경은 하지 않는다.
- `apf_ajd/substrate/repository.py`: 작업 저장소 읽기와 결정론적 스냅샷 추출을 제공한다. git checkout/clone은 수행하지 않는다.
- 다음 구현 단위: diff 경로/형식 검증, 격리 워크트리, 테스트 실행 어댑터. 각 기능은 AJD 범위와 등록 도구 계약을 먼저 정의한 뒤 추가한다.

## 라이선스

Agentless 배포본은 MIT License를 포함한다. 추후 Agentless 원본 코드 일부를 문자 그대로 복사하거나 실질적으로 수정해 포함할 경우, 해당 파일과 함께 upstream 저작권 및 MIT 허가문을 보존한다. 현재의 신규 모듈은 원본 코드 복사가 아니라 기능적 아이디어를 참고하여 독립 구현한 것이다.
