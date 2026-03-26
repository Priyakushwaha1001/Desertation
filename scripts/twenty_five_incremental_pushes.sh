#!/usr/bin/env bash
# Creates 25 sequential commits and pushes each to $ORIGIN (default: local bare repo).
# Sleeps 120–300 seconds between pushes. Requires: git, empty branch or reset first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export GIT_AUTHOR_EMAIL="${GIT_AUTHOR_EMAIL:-currency-app@local.dev}"
export GIT_AUTHOR_NAME="${GIT_AUTHOR_NAME:-Currency Recognition}"
git config user.email "$GIT_AUTHOR_EMAIL"
git config user.name "$GIT_AUTHOR_NAME"

ORIGIN="${ORIGIN:-/tmp/currency_recognition_bare.git}"
rm -rf "$ORIGIN"
git init --bare "$ORIGIN"
git remote remove origin 2>/dev/null || true
git remote add origin "$ORIGIN"

run_step() {
  local idx="$1" msg="$2"
  shift 2
  git add -- "$@"
  git commit -m "$msg"
  git push -u origin HEAD
  if [[ "$idx" -lt 25 ]]; then
    if [[ "${SKIP_SLEEP:-0}" == "1" ]]; then
      echo "[$(date "+%Y-%m-%dT%H:%M:%S%z")] SKIP_SLEEP=1 — no delay before next commit."
    else
      local s=$((120 + RANDOM % 181))
      echo "[$(date "+%Y-%m-%dT%H:%M:%S%z")] Completed push $idx/25 — sleeping ${s}s (~$((s / 60))m) before next commit..."
      sleep "$s"
    fi
  fi
}

run_step 1  "chore: ignore Rails tmp/logs, SQLite DB, and ML artifacts" \
  .gitignore

run_step 2  "chore: add Gemfile and Ruby project metadata" \
  Gemfile Gemfile.lock Rakefile config.ru .ruby-version

run_step 3  "docs: add project README" \
  README.md

run_step 4  "feat(rails): add core application and database config" \
  config/boot.rb config/environment.rb config/application.rb config/database.yml

run_step 5  "feat(rails): add environment-specific settings" \
  config/environments/development.rb config/environments/production.rb config/environments/test.rb

run_step 6  "feat(rails): routes, importmap, and inflections" \
  config/routes.rb config/importmap.rb config/initializers/inflections.rb

run_step 7  "chore: add Rails binstubs" \
  bin/rails bin/rake bin/setup bin/bundle

run_step 8  "feat(web): add controllers and Python API URL config" \
  app/controllers/application_controller.rb app/controllers/currencies_controller.rb

run_step 9  "feat(ui): add application layout and styles" \
  app/views/layouts/application.html.erb

run_step 10 "feat(ui): add upload and camera capture on home page" \
  app/views/currencies/index.html.erb

run_step 11 "feat(ui): add prediction result and Grad-CAM view" \
  app/views/currencies/result.html.erb

run_step 12 "feat(assets): add JavaScript entrypoints and stylesheet" \
  app/assets/config/manifest.js app/assets/stylesheets/application.css \
  app/javascript/application.js app/javascript/camera.js

run_step 13 "chore(db): add schema and seeds" \
  db/schema.rb db/seeds.rb

run_step 14 "test: add test helper and public robots.txt" \
  test/test_helper.rb public/robots.txt

run_step 15 "feat(ml): add training config and Python dependencies" \
  ml_training/config.py ml_training/requirements.txt

run_step 16 "feat(ml): add Kaggle dataset download script" \
  ml_training/download_datasets.py

run_step 17 "feat(ml): add data pipeline and augmentations" \
  ml_training/data_pipeline.py

run_step 18 "feat(ml): add CNN model definitions" \
  ml_training/models.py

run_step 19 "feat(ml): add training loop and checkpoint selection" \
  ml_training/train.py

run_step 20 "feat(ml): add evaluation metrics and Grad-CAM helpers" \
  ml_training/evaluate.py ml_training/gradcam.py

run_step 21 "feat(ml): add HuggingFace fallback loader" \
  ml_training/fallback_model.py

run_step 22 "feat(ml): add Flask inference API" \
  ml_training/app.py

run_step 23 "feat(docker): add compose stack and Dockerfiles" \
  Dockerfile ml_training/Dockerfile docker-compose.yml .dockerignore ml_training/.dockerignore

run_step 24 "chore: add Makefile for compose shortcuts" \
  Makefile

run_step 25 "chore: add bin/dev helper and incremental push script" \
  bin/dev scripts/twenty_five_incremental_pushes.sh

echo "Done: 25 commits pushed to origin ($ORIGIN)."
