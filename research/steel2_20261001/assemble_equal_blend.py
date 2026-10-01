"""Assemble a fixed 50/50 ensemble of two frozen predictions; never fit weights.

Inputs may be regenerated from MODEL_REPRODUCTION. Only predicted columns are
read. There is no training, label input, calibration, or network operation.
"""
from pathlib import Path
from decimal import Decimal
import argparse
import csv
import hashlib
import io
import json
import zipfile

FIELDS = ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']


def read_predictions(path):
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['result.csv']:
            raise ValueError('Input must contain only result.csv')
        raw = archive.read('result.csv')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if reader.fieldnames != FIELDS:
        raise ValueError('Unexpected prediction columns')
    rows = list(reader)
    if len(rows) != 322 or len({r['sample_id'] for r in rows}) != 322:
        raise ValueError('Expected 322 unique samples')
    for row in rows:
        for field in FIELDS[1:]:
            value = Decimal(row[field])
            if not value.is_finite() or value <= 0:
                raise ValueError('Non-positive or non-finite prediction')
    return raw, rows


def assemble(bilinear_zip, attention_pc_zip, output_dir):
    source_a, a = read_predictions(bilinear_zip)
    source_b, b = read_predictions(attention_pc_zip)
    if [r['sample_id'] for r in a] != [r['sample_id'] for r in b]:
        raise ValueError('Source identifiers/order differ')
    if [r['pred_tap_iron'] for r in a] != [r['pred_tap_iron'] for r in b]:
        raise ValueError('Frozen Iron parent differs')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    for left, right in zip(a, b):
        prediction = (Decimal(left['pred_tap_time_len']) + Decimal(right['pred_tap_time_len'])) / 2
        writer.writerow({'sample_id': left['sample_id'],
                         'pred_tap_iron': left['pred_tap_iron'],
                         'pred_tap_time_len': format(prediction, '.6f')})
    raw = stream.getvalue().encode('utf-8')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'result.csv'
    zip_path = output_dir / '求放过_bf_tap_predict_round2.zip'
    csv_path.write_bytes(raw)
    member = zipfile.ZipInfo('result.csv', date_time=(2026, 10, 1, 0, 0, 0))
    member.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(member, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return {'candidate': 'C063xC064_EqualBlend', 'rows': 322,
            'formula': '0.5*C063_Bilinear + 0.5*C064_AttentionPC',
            'zip': str(zip_path.resolve()), 'csv_sha256': hashlib.sha256(raw).hexdigest(),
            'zip_sha256': hashlib.sha256(zip_path.read_bytes()).hexdigest(),
            'source_csv_sha256': [hashlib.sha256(source_a).hexdigest(), hashlib.sha256(source_b).hexdigest()],
            'weights_fitted': False, 'new_training': False, 'labels_used': False,
            'official_score': None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bilinear-zip', type=Path, required=True)
    parser.add_argument('--attention-pc-zip', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(assemble(args.bilinear_zip, args.attention_pc_zip, args.output_dir), ensure_ascii=False))
