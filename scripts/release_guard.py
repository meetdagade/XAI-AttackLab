"""Fail closed on changed result content, unreviewed inventory and sensitive text."""
import hashlib
import re
import socket
import sys
from zipfile import ZipFile

LIMIT = 5_000_000
PREFIX = 'XAI-AttackLab/'
REVIEW = 'a801b8097787e55a35a080faae1c513950f8577aa8ac54adadf028643dea88d8'
OUTCOMES = 'results/a4/public_case_outcomes.csv'
PENDING = 'PENDING_AUTHOR_APPROVAL.md'
NOTICE = b'# Pending author approval\n\nPrivate review only. Do not distribute. See DATA_AVAILABILITY.md.\n'
OUTCOME_SHA = '479f25681a7566807fa4bb267e18dbb6effcc2b3853c4d5846f0af37e4643d45'
PATTERNS = {
    'email': r'[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b',
    'credential': (r'''(?:api[ _-]?key|access[ _-]?key|secret|password|passwd|pwd|token|signature|[?&]sig)'''
                   r'''["']?\s*[:=]\s*\S|bearer\s+[a-z\d_./+=-]{6,}|-----BEGIN (?:\w+ )?PRIVATE KEY'''
                   r'|(?:sk-|github_pat_|gh[pousr]_|xox[bpars]-|AIza)[\w-]{15,}|(?:AKIA|ASIA)[A-Z0-9]{16}'
                   r'|eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]+|://[^/\s:@]+:[^/\s@]+@'),
    'personal path': r'(?<!\w)[a-z]:[\\/]|[/\\]+(?:users|home|documents and settings)[/\\]+|meet[_-]dagade',
    'host': rf'(?<![\w-]){re.escape(socket.gethostname())}(?![\w-])|\b(?:desktop|laptop|win)-[a-z\d]{{6,}}\b',
    'private path': r'(?:^|[/\\\s])notes[/\\]|\.playwright[-]mcp|(?:^|/)\.git/',
    'case data': r'\b(?:source_id|row_index|validation_case|pair_id|case_id|src_ip|dst_ip)\b(?=,|"\s*:)',
}
CHECKS = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}


def review_digest(files):
    # Pin all names plus every reviewed historical result, independently of SHA256SUMS.
    h = hashlib.sha256()
    for name, data in sorted(files.items()):
        h.update(name.encode() + b'\0')
        if name.startswith('results/'):
            h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def findings(files):
    for name, data in files.items():
        if len(data) > LIMIT:
            yield name, 0, f'{len(data)} bytes'
        try:
            content = data.decode('utf8')
        except UnicodeError:
            yield name, 0, 'binary'
            continue
        for i, line in enumerate([name, *content.splitlines()]):
            for key, check in CHECKS.items():
                if check.search(line) and not (key == 'email' and name.endswith('.py') and
                                               re.search(r'@(?:np|norm|mat)\.\w+\(', line)):
                    yield name, i, key
        if b'\0' in data:
            yield name, 0, 'binary'


def guard(files):
    if OUTCOMES in files or PENDING in files:
        files = files.copy()
        if (files.pop(PENDING, None) != NOTICE or
                hashlib.sha256(files.pop(OUTCOMES, b'')).hexdigest() != OUTCOME_SHA):
            raise ValueError('Unreviewed outcomes or missing author approval notice')
    issues = list(findings(files))
    if review_digest(files) != REVIEW:
        issues.append(('SHA256SUMS', 0, 'unreviewed inventory or result bytes'))
    if issues:
        raise ValueError('\n'.join(f'{f}:{i} {why}' for f, i, why in issues))


def audit(path):
    with ZipFile(path) as z:
        if z.comment or any(not f.filename.startswith(PREFIX) or f.comment or f.extra
                            or f.file_size > LIMIT for f in z.infolist()):
            raise ValueError('Unexpected ZIP metadata, name or oversized entry')
        files = {f.filename[len(PREFIX):]: z.read(f) for f in z.infolist()}
        if len(files) != len(z.infolist()):
            raise ValueError('Duplicate ZIP member')
    actual = sorted(f'{hashlib.sha256(data).hexdigest()}  {name}'
                    for name, data in files.items() if name != 'SHA256SUMS')
    if actual != sorted(files['SHA256SUMS'].decode().splitlines()):
        raise ValueError('Archive checksum or inventory mismatch')
    guard(files)
    print(f'{len(actual)} digests verified, largest member {max(map(len, files.values()))} bytes')


if __name__ == '__main__':
    audit(sys.argv[1])
