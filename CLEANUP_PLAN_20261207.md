CLEANUP_PLAN_20261207 - D20
================================
KEEP (runtime hard deps, verified by reference scan):
  api/ solver/ cnn/ vendor/ logs/ __cache/ .venv/ .git/
  run.py config.py VERSION requirements.txt Dockerfile docker-compose.yml
  .dockerignore .env.example README.md LICENSE DEPLOY.md USAGE.md
  reports/FINAL_26_20261207_v10.md reports/FINAL_VERIFY_26_20261206.json

DELETE dirs (0 runtime refs):
  youhua _real _tmp_enh archive bench_tool data deploy g6_service interactive
  mock_id_card scripts server_backup server_snapshot tools web xunlian2
  __pycache__ _cache reports(rest)

DELETE root junk: *.bak_* D6*.txt *.docx tmp_*.py _*.py _*.png _*.txt _*.json
  _*.ps1 _*.log index.js SampleCardMaker.spec cleanup-*.json goal-objective.md
  requirements.d5.txt TRAINING_PLAN.md

PROTECTED: logs __cache/models __cache/pw __cache/rotfeat __cache/torch cnn vendor .venv

MODE: soft delete -> H:\qinglong\ddddocr\_trash_20261207
VERIFY: restart both ports, smoke26 must be 26/26
