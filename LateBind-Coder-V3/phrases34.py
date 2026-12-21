"""Train with different sentence structures, hold back four complete prompt styles."""
from tasks import partition,variants


def phrases(t,n):
    b=t.bound
    yes='at least' if t.inclusive else 'greater than'
    alt='no smaller than' if t.inclusive else 'strictly larger than'
    inv='less than' if t.inclusive else 'less than or equal to'
    sym='>=' if t.inclusive else '>'
    d=t.divisor
    top=f'{yes} {b}'+(f' and not divisible by {d}' if d else '')
    keep=f'{alt} {b}'+(f' and not multiples of {d}' if d else '')
    drop=f'{inv} {b}'+(f' or divisible by {d}' if d else '')
    excl=f', excluding multiples of {d},' if d else ','
    pred=f'x {sym} {b}'+(f' and x % {d} != 0' if d else '')
    a=t.amount
    plus=t.op=='plus'
    listout=t.reduce=='list'
    change=f'add {a} to each' if plus else f'multiply each by {a}'
    synonym=f'increase each by {a}' if plus else f'scale each by {a}'
    expression=f'x {"+" if plus else "*"} {a}'
    action=f'values {t.op} {a}'
    result='a list' if listout else 'the sum'
    end='Return a list of the results.' if listout else 'Return the sum of the results.'
    end2='Give back the resulting list in the original order.' if listout else 'Give back the total of the results.'
    noun='a list in input order' if listout else 'a single total'
    return [
      f'Choose those entries of {n} that are {top}. I need {result} of {action}.',
      f'I need {result} of {action}. Use the numbers from {n} that are {keep}.',
      f'Select values from {n} that are {top}. Then {change}. {end}',
      f'{end} From {n}, take only elements that are {top}. Then {change}.',
      f'Discard elements of {n} that are {drop}. Then {change}. {end}',
      f'Remove anything {drop} from {n}. For the rest, {change}. {end2}',
      f'For entries of {n} {keep}, {synonym}. {end2}',
      f'Keep numbers in {n} {alt} {b}{excl} and {change}. {end}',
      f'{end2} For numbers in {n} that are {keep}, {synonym}.',
      f'Each x from {n} must satisfy {pred}. Compute {expression} for survivors. Output {noun}.',
      f'Output {noun}. For each x in {n} with {pred}, compute {expression}.',
      f'From the input list, keep numbers {top}. Then {synonym}. {end}',
      # Locked development styles: combinations and sentence structures never used for training.
      f'Please produce {noun}. Look through {n} for numbers {keep}. For each match, {change}.',
      f'In {n}, ignore every entry that is {drop}. What remains should undergo this operation: {synonym}. {end}',
      f'Given a sequence, consider only the elements {alt} {b}{excl} then {synonym}. {end2}',
      f'Use the rule {expression} on each x for which {pred}. From {n}, produce {noun}.']


def make(train):
    bank,iid,_=partition()
    keys=['ask34','neg34','implicit34','math34']
    for i,t in enumerate(bank if train else iid):
        r=next(variants(t))
        for j,text in enumerate(phrases(t,r['name'])):
            if (j<12)!=train:
                continue
            row=dict(r,task=text,group='phrases',style=j)
            if not train:
                row.update(split=keys[j-12],tests=t.tests())
            yield row

