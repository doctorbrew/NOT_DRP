"""Common trace selection for extraction and coaddition."""


def select_trace(catalogue, objid):
    names = list(catalogue['name'])
    if not names or len(set(names)) != len(names):
        raise ValueError('Empty or ambiguous trace catalogue')
    if objid is None:
        if len(names) != 1:
            raise ValueError('Specify --objid for multiple traces: ' + ', '.join(names))
        return names[0]
    if str(objid).isdecimal() and int(objid) < len(names):
        return names[int(objid)]
    if objid in names:
        return objid
    raise ValueError(f'Invalid --objid {objid}')
