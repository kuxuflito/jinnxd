#!/usr/bin/env python3
"""Build original import-free fixtures; inspect structure without executing ARM."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parent
PAGE = 4096
LIMIT = 128 * 1024
EXPORTS = (
    'nnjitpluginGetVersion', 'nnjitpluginConfigure', 'nnjitpluginOnPrepared',
    'nnjitpluginControl', 'nnjitpluginGenerateCode',
    'nnjitpluginResolveBasicSymbols', 'nnjitpluginSetupDiagnostics',
    'nnjitpluginFixtureHelper',
)


def aligned(value, alignment=PAGE):
    return (value + alignment - 1) & -alignment


def elf_text(path):
    data = path.read_bytes()
    if len(data) > LIMIT or data[:6] != b'\x7fELF\x02\x01':
        raise ValueError('expected bounded ELF64 little-endian object')
    if struct.unpack_from('<H', data, 18)[0] != 183:
        raise ValueError('expected AArch64')
    start = struct.unpack_from('<Q', data, 40)[0]
    entsize, count, names_index = struct.unpack_from('<HHH', data, 58)
    if entsize != 64 or count > 64 or start + count * entsize > len(data):
        raise ValueError('invalid section table')
    sections = [struct.unpack_from('<IIQQQQIIQQ', data, start + n * 64)
                for n in range(count)]
    def contents(section):
        offset, size = section[4:6]
        if offset + size > len(data):
            raise ValueError('section out of bounds')
        return data[offset:offset + size]
    names = contents(sections[names_index])
    def string(table, offset):
        end = table.find(b'\0', offset)
        if end < 0:
            raise ValueError('unterminated string')
        return table[offset:end].decode('ascii')
    text_index = next(i for i, section in enumerate(sections)
                      if string(names, section[0]) == '.text')
    symbols = {}
    for section in sections:
        if section[1] in (4, 9) and section[5]:
            raise ValueError('unresolved relocation section')
        if section[1] != 2:
            continue
        strings = contents(sections[section[6]])
        table = contents(section)
        if section[9] != 24 or len(table) % 24:
            raise ValueError('invalid symbol table')
        for pos in range(0, len(table), 24):
            name, info, _, index, value, size = struct.unpack_from('<IBBHQQ', table, pos)
            name = string(strings, name)
            if name and index == 0:
                raise ValueError('undefined symbol: ' + name)
            if info == 0x12:
                if index != text_index:
                    raise ValueError('export outside text')
                symbols[name] = (value, size)
    return contents(sections[text_index]), symbols


def nro(text, symbols):
    if len(text) > LIMIT // 2 or len(text) < 0x80:
        raise ValueError('fixture text out of bounds')
    text_size = aligned(len(text))
    ro_start, data_start = text_size, text_size + PAGE
    image = bytearray(data_start + PAGE)
    image[:len(text)] = text
    struct.pack_into('<II', image, 0, 0x14000020, ro_start)
    image[0x10:0x14] = b'NRO0'
    struct.pack_into('<II', image, 0x18, len(image), 0)
    struct.pack_into('<IIIIIII', image, 0x20,
                     0, text_size, ro_start, PAGE, data_start, PAGE, PAGE)
    image[0x40:0x60] = hashlib.sha256(text).digest()
    strings = bytearray(b'\0')
    dynsym = bytearray(24)
    for name, (value, size) in sorted(symbols.items()):
        if not 0x80 <= value < text_size or value + size > len(text):
            raise ValueError('invalid export extent')
        dynsym += struct.pack('<IBBHQQ', len(strings), 0x12, 0, 1, value, size)
        strings += name.encode('ascii') + b'\0'
    str_offset = ro_start + 0x100
    sym_offset = aligned(str_offset + len(strings), 8)
    hash_offset = aligned(sym_offset + len(dynsym), 8)
    count = len(symbols) + 1
    hashes = struct.pack('<' + 'I' * (3 + count), 1, count, 1,
                         0, *range(2, count), 0) if count > 1 else struct.pack('<IIII', 1, 1, 0, 0)
    if hash_offset + len(hashes) > data_start:
        raise ValueError('dynamic data exceeds RO page')
    image[str_offset:str_offset + len(strings)] = strings
    image[sym_offset:sym_offset + len(dynsym)] = dynsym
    image[hash_offset:hash_offset + len(hashes)] = hashes
    tags = [(5, str_offset), (10, len(strings)), (6, sym_offset), (11, 24),
            (4, hash_offset)]
    if 'nnjitpluginFixtureHelper' in symbols:
        helper_index = sorted(symbols).index('nnjitpluginFixtureHelper') + 1
        relocations = (struct.pack('<QQq', data_start + 16, 1027, len(image)) +
                       struct.pack('<QQq', len(image), helper_index << 32 | 257, 0))
        relocation_offset = aligned(hash_offset + len(hashes), 8)
        if relocation_offset + len(relocations) > data_start:
            raise ValueError('relocations exceed RO page')
        image[relocation_offset:relocation_offset + len(relocations)] = relocations
        tags.extend([(7, relocation_offset), (8, len(relocations)), (9, 24)])
    tags.append((0, 0))
    dynamic = b''.join(struct.pack('<QQ', tag, value) for tag, value in tags)
    image[ro_start:ro_start + 4] = b'MOD0'
    struct.pack_into('<IIIIII', image, ro_start + 4,
                     0x40, len(image) - ro_start, len(image) + PAGE - ro_start,
                     0, 0, 0)
    image[ro_start + 0x40:ro_start + 0x40 + len(dynamic)] = dynamic
    struct.pack_into('<IIII', image, 0x70, str_offset, len(strings), sym_offset, len(dynsym))
    return bytes(image)


def nrr(image, program_id):
    record = bytearray(PAGE)
    record[:4] = b'NRR0'
    struct.pack_into('<QI', record, 0x330, program_id, len(record))
    record[0x33c] = 1
    struct.pack_into('<II', record, 0x340, 0x350, 1)
    record[0x350:0x370] = hashlib.sha256(image).digest()
    return bytes(record)


def compile_source(source, name, defines=()):
    output = ROOT / (name + '.o')
    command = [shutil.which('clang'), '--target=aarch64-none-elf', '-c',
               '-x', 'assembler-with-cpp', '-I', str(ROOT),
               *['-D' + value for value in defines], str(ROOT / source), '-o', str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    return elf_text(output)


def inspect(image):
    if len(image) > LIMIT or image[0x10:0x14] != b'NRO0':
        raise ValueError('invalid NRO')
    size = struct.unpack_from('<I', image, 0x18)[0]
    if size != len(image):
        raise ValueError('wrong image size')
    sections = [struct.unpack_from('<II', image, 0x20 + n * 8) for n in range(3)]
    end = 0
    for start, length in sections:
        if start != end or start % PAGE or length % PAGE:
            raise ValueError('noncontiguous or unaligned section')
        end = start + length
    if end != size:
        raise ValueError('bad segment extent')
    mod0 = struct.unpack_from('<I', image, 4)[0]
    if image[mod0:mod0 + 4] != b'MOD0':
        raise ValueError('missing MOD0')
    strings, string_size, symbols, symbol_size = struct.unpack_from('<IIII', image, 0x70)
    if symbols + symbol_size > sections[2][0] or strings + string_size > symbols:
        raise ValueError('bad dynamic metadata ranges')
    decoded = {}
    for position in range(symbols + 24, symbols + symbol_size, 24):
        name, info, _, section, value, length = struct.unpack_from('<IBBHQQ', image, position)
        if name >= string_size or info != 0x12 or section != 1:
            raise ValueError('bad export')
        stop = image.index(b'\0', strings + name, strings + string_size)
        decoded[image[strings + name:stop].decode('ascii')] = {'offset': value, 'size': length}
    return {'size': size, 'segments': sections, 'exports': decoded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--program-id', type=lambda value: int(value, 0), default=0)
    arguments = parser.parse_args()
    if not 0 <= arguments.program_id < 1 << 64:
        parser.error('program ID must fit u64')
    text, symbols = compile_source('plugin.S', 'plugin')
    if set(symbols) != set(EXPORTS):
        raise ValueError('unexpected plugin exports')
    plugin = nro(text, symbols)
    if struct.unpack_from('<I', plugin, 0x30)[0] != 0x2000:
        raise ValueError('plugin state address requires data segment at 0x2000')
    (ROOT / 'plugin.nro').write_bytes(plugin)
    record = nrr(plugin, arguments.program_id)
    (ROOT / 'plugin.nrr').write_bytes(record)
    if record[0x350:0x370] != hashlib.sha256(plugin).digest():
        raise ValueError('NRR hash mismatch')
    manifest = {'program_id': hex(arguments.program_id), 'runtime_executed': False,
                'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in ('plugin.S', 'client.S', 'build.py')},
                'nrr_signed': False, 'plugin': inspect(plugin), 'clients': {}}
    for name, mode, client_cache in (('normal', 0, 1), ('publication', 0, 0),
                                     ('brk', 1, 1), ('fault', 2, 1), ('loop', 3, 1), ('sleep', 4, 1)):
        text, symbols = compile_source('client.S', 'client-' + name,
                (f'FINAL_MODE={mode}', f'CLIENT_CACHE={client_cache}',
                 f'NRR_SIZE={len(record)}', f'NRO_SIZE={len(plugin)}'))
        image = nro(text, symbols)
        (ROOT / ('client-' + name + '.nro')).write_bytes(image)
        manifest['clients'][name] = inspect(image)
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'structural_check': 'complete', 'runtime_executed': False,
                      'plugin_size': len(plugin), 'clients': list(manifest['clients']),
                      'program_id': manifest['program_id']}, indent=2))


if __name__ == '__main__':
    main()
