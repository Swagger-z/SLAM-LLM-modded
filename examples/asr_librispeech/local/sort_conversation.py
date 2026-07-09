def parse_key4swbd(key):
    parts = key.split('_')
    id_part = parts[0] + '_' + parts[1].split('-')[0]
    num = parts[2].split('-')[0]
    return id_part, num

def parse_key4librispeech(key):
    parts = key.split('_')
    id_and_num = parts[0].split('-')
    id_part = id_and_num[0] + '-' + id_and_num[1]
    num = id_and_num[2]
    return id_part, num

def parse_key4magicdata(key):
    parts = key.split('_')
    id_part = parts[0] + '_' + parts[1].split('-')[0]
    num = parts[2].split('-')[0]
    return id_part, num
