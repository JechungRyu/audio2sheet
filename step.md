Phase 1 구현을 완료했습니다.

추가된 구성:
- [audio_prep.py](/home/ryuzc/Code/audio2sheet/backend/audio_prep.py)
  - FFmpeg 기반 44.1kHz PCM WAV 변환
  - 무음 시작/끝 트림, 길이 제한 옵션
  - SHA-256 입력·옵션 기반 캐시
  - /mnt/c 캐시 경로 차단, 디스크 여유 공간 가드
  - 실패 시 임시 산출물 정리 및 안정적인 오류 코드 반환
- [system_check.py](/home/ryuzc/Code/audio2sheet/tools/system_check.py): RAM, 디스크, FFmpeg, GPU 상태 JSON 점검
- [measure_command.py](/home/ryuzc/Code/audio2sheet/tools/measure_command.py): 자식 프로세스 피크 RSS·VRAM 측정
- [.wslconfig.example](/home/ryuzc/Code/audio2sheet/.wslconfig.example)
- [Phase 1 검증 문서](/home/ryuzc/Code/audio2sheet/docs/phase-1.md)
- [단위 테스트](/home/ryuzc/Code/audio2sheet/tests/test_audio_prep.py), 런타임 산출물 제외용 [.gitignore](/home/ryuzc/Code/audio2sheet/.gitignore)
검증 결과:
- pytest: 2 passed
- 3분짜리 로컬 생성 MP3 → 180초, 44.1kHz, 스테레오 PCM WAV 변환 성공
- 동일 입력 재실행에서 cache_hit: true
- 변환 피크 RSS: 약 85.5MiB (89,686,016 bytes)
- 이 실행 환경은 NVML 접근을 제한해 VRAM 값은 측정하지 못했습니다. 사용자 WSL에서는 이미 nvidia-smi가 정상 확인됐으므로, 아래 명령으로 실제 피크 VRAM을 기록하면 됩니다.
uv run python tools/system_check.py --json --work-dir work

uv run python tools/measure_command.py -- \
  uv run python -m backend.audio_prep \
  your-song.mp3 --trim-silence --max-duration 180


Phase 2 구현을 완료했습니다. 실제 htdemucs GPU 검증만 로컬 모델 가중치 준비 후 남아 있습니다.

추가된 파일:
- [separate.py](/home/ryuzc/Code/audio2sheet/backend/separate.py)
  - Demucs를 항상 별도 서브프로세스로 실행
  - SHA-256(audio + Demucs 버전 + 모델 + 모델 해시 + segment/overlap/shifts/stems) 캐시
  - GTX 1650용 기본값: segment 7초, overlap 0.15, shifts 0
  - 선택 스템만 캐시에 보존하고 나머지 worker 산출물 즉시 삭제
  - CUDA OOM 시 CPU 한 번 자동 재시도
  - 실패 시 임시 캐시 삭제 및 오류 코드 반환
  - 런타임 모델 다운로드 금지: 로컬 work/models/demucs만 사용
- [Phase 2 검증 문서](/home/ryuzc/Code/audio2sheet/docs/phase-2.md)
- [분리 테스트](/home/ryuzc/Code/audio2sheet/tests/test_separate.py)


Phase 3의 MIDI 후처리까지 구현·검증했습니다.

추가 파일:
- [postprocess.py](/home/ryuzc/Code/audio2sheet/backend/postprocess.py)
- [후처리 테스트](/home/ryuzc/Code/audio2sheet/tests/test_postprocess.py)
- [Phase 3 검증 문서](/home/ryuzc/Code/audio2sheet/docs/phase-3.md)
기능:
- Raw MIDI 비파괴 보존
- 최소 노트 길이·벨로시티 필터
- 짧은 고립 옥타브 스파이크 제거
- off, 1/8, 1/16, triplet 그리드 퀀타이즈
- SHA-256(raw MIDI + 파라미터) 기반 clean MIDI 캐시
- 실패 시 임시 산출물 정리 및 오류 코드 반환
실제 bass 전사 결과:
- 입력: 419 notes
- 제거: 옥타브 스파이크 16개
- 출력: 403 notes
- 생성 파일: clean_bass_basic_pitch.mid
- 후처리 시간: 0.421초
- 피크 RSS: 약 68.5MiB
- 재실행: cache_hit: true
- 전체 테스트: 10 passed
Raw MIDI는 그대로 남아 있고 clean MIDI만 별도 캐시에 저장됩니다.


Phase 4에서는 clean MIDI를 MusicXML로 내보내고, 파이프라인을 127.0.0.1 FastAPI 작업 큐로 연결하겠습니다. 먼저 현재 캐시 산출물과 설치된 FastAPI·MusicXML 변환 라이브러리를 확인한 뒤 API, 큐, runner를 구현하겠습니다.  