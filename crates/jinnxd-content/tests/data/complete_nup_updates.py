"""Rewrites the NUP fixtures so that every update carries complete sections.

Usage: python3 -I complete_nup_updates.py nup-bundle.nup nup-update.nup

Both files are rewritten in place. Each update's ExeFS and RomFS become the
base's tree with the update's own entries in place, minus the base-only
`subsdk0` module and `removed` file that the script adds to the base. Each
NSO's data segment is padded with zeros to 0x1000 bytes, so that NSO patches,
whose offsets count the 0x100-byte header, fall inside the module. Running
the script again leaves the files unchanged. It needs Python 3.14 or later
for `compression.zstd`.
"""
import copy
import hashlib
import struct
import sys
from compression import zstd

HEADER_SIZE = 0x80
TOC_HEADER_SIZE = 0x30
PACKAGE_SIZE = 0x40
DIRECTORY_SIZE = 0x18
FILE_SIZE = 0x50
ABSENT = 0xFFFFFFFF
EXTENT_ALIGNMENT = 16
KIND_UPDATE = 1
CODEC_ZSTD = 1
NSO_DATA_SEGMENT_HEADER = 0x30
NSO_DATA_SEGMENT_SIZE = 0x1000
ZSTD_LEVEL = 19
BASE_ONLY = {'exefs': 'subsdk0', 'romfs': 'removed'}


def read(path):
    data = open(path, 'rb').read()
    toc_offset, toc_size = struct.unpack_from('<QQ', data, 8)
    package_count = struct.unpack_from('<I', data, 0x48)[0]
    toc = data[toc_offset:toc_offset + toc_size]
    directory_count, file_count, pool_offset, pool_size = struct.unpack_from('<QQQQ', toc, 8)
    strings = toc[pool_offset:pool_offset + pool_size]
    directories = TOC_HEADER_SIZE + package_count * PACKAGE_SIZE
    files = directories + directory_count * DIRECTORY_SIZE
    children = files + file_count * FILE_SIZE

    def name(record):
        offset, length = struct.unpack_from('<II', record, 0)
        return strings[offset:offset + length].decode()

    def child_nodes(directory):
        start, count = struct.unpack_from('<II', toc, directories + directory * DIRECTORY_SIZE + 8)
        return [struct.unpack_from('<I', toc, children + 4 * (start + i))[0] for i in range(count)]

    def node(index):
        if index >= directory_count:
            at = files + (index - directory_count) * FILE_SIZE
            record = toc[at:at + FILE_SIZE]
            size, start, stored = struct.unpack_from('<QQQ', record, 8)
            return {'name': name(record), 'size': size, 'data': data[start:start + stored],
                    'digest': record[0x20:0x40], 'codec': record[0x40]}
        at = directories + index * DIRECTORY_SIZE
        return {'name': name(toc[at:at + DIRECTORY_SIZE]),
                'children': [node(child) for child in child_nodes(index)]}

    packages = []
    for index in range(package_count):
        at = TOC_HEADER_SIZE + index * PACKAGE_SIZE
        record = toc[at:at + PACKAGE_SIZE]
        title_id, root, exefs, romfs, version = struct.unpack_from('<QIIII', record, 0)
        meta_start, meta_size = struct.unpack_from('<QI', record, 0x20)
        sections = {child: node(child)['name'] for child in child_nodes(root)}
        packages.append({'title_id': title_id, 'version': version, 'kind': record[0x18],
                         'flags': record[0x19], 'tree': node(root),
                         'exefs': sections.get(exefs), 'romfs': sections.get(romfs),
                         'meta': data[meta_start:meta_start + meta_size]})
    return data[:HEADER_SIZE], packages


def child(tree, name):
    return next((entry for entry in tree['children'] if entry['name'] == name), None)


def write(path, header, packages):
    strings = bytearray()
    pool = {}

    def string(name):
        encoded = name.encode()
        if encoded not in pool:
            pool[encoded] = len(strings)
            strings.extend(encoded)
        return pool[encoded], len(encoded)

    # Directories are numbered breadth-first per package, then files in directory order.
    directories = []
    for package in packages:
        queue = [package['tree']]
        while queue:
            tree = queue.pop(0)
            if 'children' in tree:
                tree['children'].sort(key=lambda entry: entry['name'].encode())
                tree['id'] = len(directories)
                directories.append(tree)
                queue.extend(tree['children'])
    files = []

    def collect(tree):
        for entry in tree['children']:
            if 'children' in entry:
                collect(entry)
            else:
                files.append(entry)

    for package in packages:
        collect(package['tree'])
    for index, entry in enumerate(files):
        entry['id'] = len(directories) + index
    children = []
    for tree in directories:
        tree['start'] = len(children)
        children.extend(entry['id'] for entry in tree['children'])
    for tree in directories:
        string(tree['name'])
    for entry in files:
        string(entry['name'])

    pool_offset = (TOC_HEADER_SIZE + len(packages) * PACKAGE_SIZE + len(directories) * DIRECTORY_SIZE
                   + len(files) * FILE_SIZE + 4 * len(children))
    toc_size = pool_offset + len(strings)
    blob = (HEADER_SIZE + toc_size + EXTENT_ALIGNMENT - 1) // EXTENT_ALIGNMENT * EXTENT_ALIGNMENT
    # Identical stored payloads share one extent, as the reader allows.
    body = bytearray()
    extents = {}
    for entry in files:
        if entry['size'] == 0:
            entry['start'] = 0
            continue
        key = (bytes(entry['data']), entry['digest'], entry['codec'])
        if key not in extents:
            extents[key] = blob + len(body)
            body.extend(entry['data'])
            body.extend(b'\0' * (-len(body) % EXTENT_ALIGNMENT))
        entry['start'] = extents[key]
    for package in packages:
        package['meta_start'] = blob + len(body) if package['meta'] else 0
        body.extend(package['meta'])

    toc = bytearray(b'TOC\x01')
    toc += struct.pack('<IQQQQQ', len(packages), len(directories), len(files), pool_offset,
                       len(strings), 0)
    for package in packages:
        roots = {entry['name']: entry['id'] for entry in package['tree']['children']}
        record = struct.pack('<QIIII', package['title_id'], package['tree']['id'],
                             roots.get(package['exefs'], ABSENT),
                             roots.get(package['romfs'], ABSENT), package['version'])
        record += bytes([package['kind'], package['flags']]) + bytes(6)
        record += struct.pack('<QI', package['meta_start'], len(package['meta']))
        toc += record.ljust(PACKAGE_SIZE, b'\0')
    for tree in directories:
        offset, length = string(tree['name'])
        toc += struct.pack('<IIIIQ', offset, length, tree['start'], len(tree['children']), 0)
    for entry in files:
        offset, length = string(entry['name'])
        stored = len(entry['data']) if entry['size'] else 0
        record = struct.pack('<IIQQQ', offset, length, entry['size'], entry['start'], stored)
        record += entry['digest'] + bytes([entry['codec']])
        toc += record.ljust(FILE_SIZE, b'\0')
    for index in children:
        toc += struct.pack('<I', index)
    toc += strings
    assert len(toc) == toc_size

    output = bytearray(header) + toc
    output += b'\0' * (blob - len(output))
    output += body
    struct.pack_into('<QQ', output, 8, HEADER_SIZE, toc_size)
    output[0x18:0x38] = hashlib.sha256(toc).digest()
    struct.pack_into('<QQ', output, 0x38, blob, len(output))
    open(path, 'wb').write(output)


def complete(update, base):
    """Gives an update the base's section trees with the update's entries in place."""
    for section in ('exefs', 'romfs'):
        own = child(update['tree'], update[section])
        merged = copy.deepcopy(child(base['tree'], base[section]))

        def overlay(target, source):
            for entry in source['children']:
                existing = child(target, entry['name'])
                if existing is not None and 'children' in entry and 'children' in existing:
                    overlay(existing, entry)
                    continue
                if existing is not None:
                    target['children'].remove(existing)
                target['children'].append(copy.deepcopy(entry))

        overlay(merged, own)
        merged['children'] = [entry for entry in merged['children']
                              if entry['name'] != BASE_ONLY[section]]
        merged['name'] = own['name']
        update['tree']['children'] = [merged if entry is own else entry
                                      for entry in update['tree']['children']]


def pad_data_segments(tree):
    """Grows the data segment, the last in each NSO file, to NSO_DATA_SEGMENT_SIZE."""
    for entry in tree['children']:
        if 'children' in entry:
            pad_data_segments(entry)
            continue
        compressed = entry['codec'] == CODEC_ZSTD
        nso = bytearray(zstd.decompress(entry['data']) if compressed else entry['data'])
        if nso[:4] != b'NSO0':
            continue
        file_offset, _, size = struct.unpack_from('<III', nso, NSO_DATA_SEGMENT_HEADER)
        assert file_offset + size == len(nso), 'the data segment ends the NSO'
        if size >= NSO_DATA_SEGMENT_SIZE:
            continue
        nso += bytes(NSO_DATA_SEGMENT_SIZE - size)
        struct.pack_into('<I', nso, NSO_DATA_SEGMENT_HEADER + 8, NSO_DATA_SEGMENT_SIZE)
        entry['size'] = len(nso)
        entry['digest'] = hashlib.sha256(nso).digest()
        entry['data'] = zstd.compress(bytes(nso), ZSTD_LEVEL) if compressed else bytes(nso)


def main(bundle_path, update_path):
    header, packages = read(bundle_path)
    base = packages[0]
    updates = [package for package in packages if package['kind'] == KIND_UPDATE]
    exefs = child(base['tree'], base['exefs'])
    romfs = child(base['tree'], base['romfs'])
    if child(exefs, BASE_ONLY['exefs']) is None:
        # The base-only module copies the newest update's main, so it shares no extent with
        # the base's main, whose record the reader tests modify.
        newest = max(updates, key=lambda package: package['version'])
        newest_main = child(child(newest['tree'], newest['exefs']), 'main')
        exefs['children'].append(dict(copy.deepcopy(newest_main), name=BASE_ONLY['exefs']))
    if child(romfs, BASE_ONLY['romfs']) is None:
        plain = child(romfs, 'plain')
        romfs['children'].append(dict(copy.deepcopy(plain), name=BASE_ONLY['romfs']))
    for update in updates:
        complete(update, base)
    for package in packages:
        pad_data_segments(package['tree'])
    write(bundle_path, header, packages)
    update_header, update_packages = read(update_path)
    for update in update_packages:
        complete(update, base)
        pad_data_segments(update['tree'])
    write(update_path, update_header, update_packages)


if __name__ == '__main__':
    main(*sys.argv[1:])
