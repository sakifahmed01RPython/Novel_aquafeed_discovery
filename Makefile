SHELL = powershell.exe
.SHELLFLAGS = -Command

ROOT = $(shell pwd)

setup:
	pip install -r requirements.txt
	New-Item -ItemType Directory -Path "$(ROOT)\models" -Force | Out-Null
	New-Item -ItemType Directory -Path "$(ROOT)\outputs" -Force | Out-Null
	Write-Host "Setup complete"

run:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

test:
	python -m pytest tests/ -v --tb=short

test-quick:
	python -m pytest tests/ -v --tb=short -k "not vect_gan"

clean:
	Remove-Item -LiteralPath "$(ROOT)\models\*" -Recurse -Force -ErrorAction SilentlyContinue
	Remove-Item -LiteralPath "$(ROOT)\outputs\*" -Recurse -Force -ErrorAction SilentlyContinue
	Remove-Item -LiteralPath "$(ROOT)\data\processed\*" -Recurse -Force -ErrorAction SilentlyContinue
	Write-Host "Cleaned artifacts"
