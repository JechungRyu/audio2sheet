단계별 개발 계획 (에이전트 실행 단위)
전사 아키텍처 원칙: `FFmpeg → Demucs → 전사 엔진 플러그인 → MIDI 후처리 → alphaTab`으로 구성한다. `transcribe.py`는 특정 모델에 고정하지 않으며, 엔진 선택·모델 버전·파라미터·실행 장치를 명시적으로 받는 플러그인 인터페이스를 제공한다. 모든 엔진은 한 번에 하나만 로드하고, 엔진 실행 종료 뒤 모델 참조 해제, `gc.collect()`, `torch.cuda.empty_cache()`를 수행한다.
Phase 1: WSL2 메모리 가드 & 환경 부트스트랩
목표: RAM 폭주 방지와 재현 가능한 Python/FFmpeg/PyTorch 환경 구축.
에이전트 태스크:
.wslconfig.example 작성 및 WSL2 내부 free -h, nvidia-smi 점검 스크립트 추가.
backend/ 가상환경 구성 가이드 및 FFmpeg 디코딩 헬퍼(audio_prep.py) 구현(표준 44.1kHz WAV 변환, 무음 트림/길이 제한 옵션).
/tmp 및 work/ 디스크 사용량 체크 유틸리티 작성.
완료 기준(DoD): 3분 MP3를 WAV로 변환 시 RAM 증가폭이 예측 가능하고, nvidia-smi가 정상 응답.
Phase 2: 스템 분리 & 캐시 계층 (Demucs)
목표: 4GB VRAM에서 OOM 없이 스템을 분리하고 해시 캐시로 재실행을 막음.
에이전트 태스크:
separate.py 구현: SHA-256(파일 + 모델명 + 세그먼트 설정) 키로 캐시 조회/저장.
VRAM 가드 적용: 세그먼트/오버랩 옵션, 선택 스템 외 즉시 삭제, 종료 시 gc.collect() + torch.cuda.empty_cache().
서브프로세스 격리 옵션 추가(프로세스 종료로 네이티브 메모리 회수 보장).
완료 기준(DoD): 3분 곡 분리 시 OOM 0회, 동일 파일 재실행 시 Demucs 스킵.
Phase 3: 플러그인 전사 & Raw 보존 (Basic Pitch 기본값)
목표: 스템별 순차 전사, 엔진별 격리, 비파괴 후처리 기반을 확보한다. 기본 엔진은 Basic Pitch이며, VRAM이 부족하거나 선택 엔진이 실패했을 때의 안전한 폴백으로 유지한다.
에이전트 태스크:
transcribe.py 구현: 공통 `TranscriptionEngine` 플러그인 인터페이스(이름, 버전/모델 해시, 지원 장치, `transcribe()` 결과)를 정의하고, 스템 리스트를 병렬이 아닌 for 루프로 순차 처리. CLI/API에서 `engine=basic_pitch|transkun|muscriptor|yourmt3` 선택을 받되, 설치되지 않았거나 비활성화된 실험 엔진은 명확한 오류 또는 Basic Pitch 폴백을 반환.
BasicPitchEngine 구현: 모든 스템의 기본값 및 안전망. `cuda` 실행 실패 시 CPU 재시도 지원.
TranskunEngine 구현(피아노/keys 스템 전용): Demucs가 분리한 `piano` 또는 `keys` 스템에만 자동 선택하고 그 외 스템은 Basic Pitch를 사용. Transkun 실패, `CUDA out of memory`, 또는 비정상 종료 시 동일 입력을 CPU 모드로 한 번 재시도한 뒤 Basic Pitch로 자동 폴백.
실험 엔진 어댑터(MuScriptor / YourMT3+ 계열): 기능 플래그로만 활성화하고, 처음에는 30~60초 구간 추론을 지원. 기본 파이프라인의 자동 선택 대상에는 넣지 않고 벤치마크 결과를 근거로 채택 여부를 결정.
엔진 캐시 키 구현: `SHA-256(audio bytes + stem_name + engine_name + engine_version + model_hash + canonical_params)`를 사용한다. `raw_<stem>_<engine>.mid`와 메타데이터(JSON: 실제 사용 엔진, 폴백 사유, 장치, 모델 해시, 실행 시간)를 함께 저장하여 서로 다른 엔진 산출물이 섞이지 않게 한다.
자동 폴백 정책 구현: 엔진 서브프로세스의 exit code가 0이 아니거나 stderr/예외에 `CUDA out of memory`가 포함되면 실패를 기록한다. CUDA 요청이었다면 먼저 동일 엔진 CPU 재시도를 시도하고, 다시 실패하거나 CPU 미지원이면 Basic Pitch로 재시도한다. Basic Pitch 자체의 실패는 오류 코드와 부분 산출물 정리 후 호출자에게 반환.
엔진별 `raw_<stem>_<engine>.mid`와 후처리 결과 `clean_<stem>_<engine>.mid`를 분리 저장. API가 기본 산출물을 하나만 노출해야 하면 실제 사용 엔진의 파일을 명시적으로 가리키는 별도 artifact manifest를 작성한다.
postprocess.py 구현: 최소 노트 길이, 벨로시티 임계값, 옥타브 스파이크 제거, 그리드 퀀타이즈(1/8, 1/16, triplet).
완료 기준(DoD): 스템 1개당 전사 완료 후 메모리 누수 없이 다음 스템으로 진행. 피아노 스템은 Transkun 우선 실행, 의도적으로 유발한 OOM/비정상 종료에서는 CPU 또는 Basic Pitch 폴백과 메타데이터 기록이 확인된다.
Phase 4: 악보 출력 & 로컬 FastAPI 브리지
목표: WSL2 엔진을 127.0.0.1:8000 API로 노출하고 Windows 뷰어와 연결.
에이전트 태스크:
export_score.py 구현: 후처리 MIDI → MusicXML 및 MIDI 생성.
main.py, queue.py, runner.py 구현: POST /jobs, GET /jobs/{id}, GET /jobs/{id}/artifacts/{name}, 작업 취소, 127.0.0.1/localhost CORS 설정.
runner.py에 메모리/타임아웃 가드(단계별 로그, 실패 시 상태 기록).
완료 기준(DoD): Windows curl 또는 브라우저 fetch로 잡 제출·폴링·파일 다운로드 왕복 성공.
Phase 5: Windows 뷰어 (alphaTab) 연동 & 교정 루프
목표: Windows 브라우저에서 악보/타브 확인, 오디오 싱크 재생, 재후처리 루프 완성.
에이전트 태스크:
viewer/ 구현: 파일 업로드, 스템 선택, 전사 엔진 및 파라미터(onset, min_note_ms, grid) 전달, alphaTab 렌더링 및 재생 커서 동기화.
재전사 없는 재후처리 엔드포인트(POST /jobs/{id}/reprocess) 연결: Demucs/전사 엔진을 건너뛰고 선택된 raw MIDI부터 다시 생성.
로컬 정적 서버 실행 스크립트(또는 127.0.0.1 서빙) 작성.
완료 기준(DoD): 파라미터 변경 시 수 초 내 악보 갱신, MIDI/MusicXML 다운로드 동작.
Phase 6: 안정화·벤치마크·문서화
목표: 장기 실행 안정성과 에이전트 회귀 테스트 확보.
에이전트 태스크:
엔진 비교 벤치마크 하네스(`benchmark_transcription.py`) 구현: 동일한 3~5개 WAV(피아노 솔로, 기타 스템, 베이스 스템, 믹스 30초 및 필요 시 밴드 60초)를 `basic_pitch`, `transkun`, 활성화된 실험 엔진에 동일 조건으로 실행. 엔진별 실행 시간, 피크 RSS, VRAM 피크(조회 가능 시), 노트 수, 옥타브 이상치 비율, 유령 노트 의심 비율, 실패/폴백 여부를 JSON으로 저장.
벤치마크 판정 기준 문서화: MuScriptor / YourMT3+ 계열은 Basic Pitch 대비 정확도 관련 이상치 비율과 자원 사용량을 나란히 검토한다. GTX 1650 4GB에서 OOM, 과도한 처리 시간, 또는 오검출 증가가 확인되면 기본 파이프라인에 채택하지 않고 실험 기능으로 유지한다.
캐시 정리(LRU/용량 상한) 정책 및 README(WSL 포트 포워딩/방화벽 주의사항) 작성.
완료 기준(DoD): 연속 5곡 처리 시 큐 멈춤·OOM 없음, pytest 통과. 벤치마크 JSON과 재현 가능한 엔진별 CLI 명령, 피크 RSS/VRAM 결과를 함께 보관한다.
