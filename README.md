# audio2sheet

음원 파일을 로컬에서 악보(MusicXML, MIDI, 베이스 타브)로 바꾸는 도구입니다.
연산은 모두 WSL2(Ubuntu)에서 하고, 화면은 Windows 브라우저로 봅니다.
설치가 끝나면 외부 네트워크를 쓰지 않습니다.

`FFmpeg → Demucs(음원 분리) → Basic Pitch(전사) → MIDI 후처리 → alphaTab`

## 요구 사항

- WSL2 Ubuntu, Python 3.11, [uv](https://docs.astral.sh/uv/), FFmpeg
- NVIDIA GPU (GTX 1650 4GB에서 확인), Windows용 NVIDIA 드라이버
- 여유 디스크: venv와 GPU 라이브러리 외에 작업용 4GB 이상

프로젝트는 WSL 파일시스템(`~/...`)에 두세요. 작업 폴더가 `/mnt/c`이면 거부합니다.

## 설치 (네트워크 필요, 한 번)

```bash
uv venv --python 3.11
uv pip install -r requirements.lock \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

# Demucs htdemucs 가중치
mkdir -p work/models/demucs
curl -fo work/models/demucs/955717e8-8726e21a.th \
  https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th
echo "models: ['955717e8']" > work/models/demucs/htdemucs.yaml
sha256sum work/models/demucs/*.th   # 8726e21a... 로 시작해야 합니다

tools/setup_tf_gpu.sh    # Basic Pitch의 GPU 라이브러리 (약 1.2GB)
tools/setup_viewer.sh    # alphaTab
```

WSL 메모리는 `.wslconfig.example`을 `%UserProfile%\.wslconfig`로 복사해 조정하고
`wsl --shutdown`으로 적용합니다.

## 실행

```bash
uv run python -m backend.main --port 8000
```

Windows 브라우저에서 <http://127.0.0.1:8000/> 을 엽니다. 사용법은
[docs/phase-5.md](docs/phase-5.md), API는 [docs/phase-4.md](docs/phase-4.md)에 있습니다.

## Windows에서 접속, 방화벽

- 서버는 WSL의 `127.0.0.1`에만 바인딩합니다. 기본(NAT) 모드의 localhost 전달로
  Windows에서 접속할 수 있고, 같은 네트워크의 다른 기기는 접속할 수 없습니다.
- **`netsh interface portproxy`나 방화벽 인바운드 규칙을 추가하지 마세요.** 필요
  없고, 로그인이 없는 API가 네트워크에 노출됩니다.
- 접속이 안 되면 `.wslconfig`에 `localhostForwarding=false`가 있는지 확인하고
  `wsl --shutdown` 후 다시 실행합니다.
- 포트가 이미 사용 중이거나 Windows가 예약한 경우 `--port`를 바꿉니다.
- mirrored 네트워크 모드는 시험하지 않았습니다.

## 저장 공간

| 위치 | 내용 | 정리 |
| --- | --- | --- |
| `work/cache/` | 다시 만들 수 있는 단계별 캐시 | 10GiB를 넘으면 오래 안 쓴 것부터 자동 삭제 (`--cache-limit-gib`) |
| `work/jobs/` | 업로드 원본, 악보, 로그 | **자동 삭제하지 않음**. 필요 없으면 직접 지우세요 |

```bash
uv run python -m backend.cache_cleanup --dry-run --limit-gib 2   # 삭제 대상 미리 보기
uv run python -m backend.cache_cleanup --limit-gib 2
```

최근 10분 안에 쓴 캐시는 실행 중인 작업이 쓰고 있을 수 있어 남깁니다.
캐시를 지워도 기존 작업의 재후처리는 됩니다. 캐시와 작업 폴더는 오디오를
하드링크로 공유하므로, 작업이 남아 있으면 그만큼은 비워지지 않습니다.

## 시험

```bash
uv run python -m pytest -q
uv run python -m tools.benchmark_transcription --separation work/cache/separation/<key>
uv run python -m tools.soak_test a.wav b.wav c.wav d.wav e.wav   # 서버 실행 중에
```

## 알려진 한계

- 전사 엔진은 Basic Pitch만 설치돼 있습니다. 드럼 악보는 만들지 않습니다.
- 템포는 곡 전체에 하나, 박자는 4/4로 가정합니다. 첫 박 위치는 자동으로 알 수 없습니다.
- 조표를 추정하지 않습니다. 타브의 줄과 프렛은 음높이로 계산한 값입니다.
- 반주 파트는 음이 많아 읽기 어렵습니다.
