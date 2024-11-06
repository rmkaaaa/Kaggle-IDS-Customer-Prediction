import pandas as pd
import numpy as np

COLUMNS = ['custid', 'health_ins']


def validate(frame, ids):
    if list(frame) != COLUMNS or frame.isna().any().any():
        raise ValueError('Missing values or incorrect columns')
    keys = frame['custid']
    if not keys.is_unique or keys.tolist() != ids.tolist():
        raise ValueError('Incorrect IDs or row order')
    values = frame['health_ins']
    if not values.isin(['TRUE', 'FALSE']).all():
        raise ValueError('Unexpected prediction')


if __name__ == '__main__':
    expected = pd.read_csv('data/customer_test_masked.csv', usecols=['custid'], dtype=str)
    result = pd.read_csv('output/submission.csv', dtype=str, header=None, names=COLUMNS)
    validate(result, expected['custid'])
    print(len(result), 'rows verified')
