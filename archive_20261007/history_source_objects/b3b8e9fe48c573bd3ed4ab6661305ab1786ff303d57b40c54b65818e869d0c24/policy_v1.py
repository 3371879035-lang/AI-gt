def decide(o):
    return {'select': [e['id'] for e in o['eligible']][:o['remaining_attempts']], 'stop': False}
