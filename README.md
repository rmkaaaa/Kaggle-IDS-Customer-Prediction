# IDS customer prediction

[Data / Данные](https://www.kaggle.com/competitions/ids-2024-customer-prediction/data)

Can we predict reported insurance coverage in unseen households?

Можно ли предсказать наличие страховки в новых домохозяйствах?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · F1 0.949504

F1 treats insured customers as positive. Only 26 of 1,401 uninsured customers were identified. The eight example IDs differ from the test IDs. The local export uses all 804 test custid values without a header. Kaggle acceptance is unverified.

Положительный класс для F1 означает наличие страховки. Модель выявила лишь 26 из 1 401 клиента без страховки. Восемь ID из примера отличаются от тестовых. Файл без заголовка содержит все 804 тестовых custid. Приём формата на Kaggle не проверен.

| Validation / Валидация | F1 |
| --- | ---: |
| baseline | 0.948968 |
| linear | 0.948083 |
| balanced | 0.806335 |
| only_sex | 0.948968 |
| only_is_employed | 0.948968 |
| only_income | 0.948968 |
| only_marital_status | 0.948968 |
| tree4 | 0.948731 |
| tree8 | 0.948797 |
| tree14 | 0.947007 |
| extra | 0.947887 |
| small | 0.949725 |
| medium | 0.949081 |
| wide | 0.949416 |
| slow | 0.949491 |
| pair | 0.949115 |
| three | 0.949081 |
| tuned | 0.949770 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
