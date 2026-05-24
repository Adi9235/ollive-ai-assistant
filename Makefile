setup:
	python -m venv venv
	./venv/Scripts/pip install -r oss_assistant/requirements.txt
	./venv/Scripts/pip install -r frontier_assistant/requirements.txt
	copy .env.example .env

run-oss:
	cd oss_assistant && python app.py

run-frontier:
	cd frontier_assistant && python app.py

eval:
	cd evaluation && python eval_runner.py

report:
	cd evaluation && python report_gen.py
