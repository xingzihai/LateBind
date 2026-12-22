# 生成对读

按作业和行号顺序为每个比较选取四种胜负的首次未选行。仅解释现象。测试及判分全量见 [样本](samples.jsonl)。

## PA11 r1-list-times-2-71-gt-3 neg34 

In vals, ignore every entry that is less than or equal to 71 or divisible by 3. What remains should undergo this operation: scale each by 2. Return a list of the results.

 pre9 pass 16/16 EOS True 

```python
def solve(vals):
    return [x * 2 for x in vals if x > 71 and x % 3 != 0]
```

 base wrong 1/16 EOS True 

```python
def solve(vals):
    return [x * (len(vals) - 1) for x in vals[::3]]
```

参考实现

```python
def solve(vals):
    return [x * 2 for x in vals if x > 71 and x % 3 != 0]
```

## PA11 r1-list-plus-11-47-ge-2 ask34 

Please produce a list in input order. Look through nums for numbers no smaller than 47 and not multiples of 2. For each match, add 11 to each.

 pre9 wrong 5/16 EOS True 

```python
def solve(nums):
    return [ + 11 for x in nums if x % 2 != 0]
```

 base pass 16/16 EOS True 

```python
def solve(nums):
    return [x + 11 for x in nums if x >= 47 and x % 2 != 0]
```

参考实现

```python
def solve(nums):
    return [x + 11 for x in nums if x >= 47 and x % 2 != 0]
```

## PA11 r1-list-plus-10-23-gt-2 ask34 

Please produce a list in input order. Look through values for numbers strictly larger than 23 and not multiples of 2. For each match, add 10 to each.

 pre9 pass 16/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

 base pass 16/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

## PA11 r1-list-plus-10-23-ge-2 ask34 

Please produce a list in input order. Look through values for numbers no smaller than 23 and not multiples of 2. For each match, add 10 to each.

 pre9 wrong 5/16 EOS True 

```python
def solve(values):
    return [ + 10 for x in values if x >= 23 and x % 2 != 0]
```

 base wrong 5/16 EOS True 

```python
def solve(values):
    return [x * 10 for x in values if x >= 23 and x % 2 != 0]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

## PA11 r1-list-plus-10-23-ge-2 implicit34 

Given a sequence, consider only the elements no smaller than 23, excluding multiples of 2, then increase each by 10. Give back the resulting list in the original order.

 pre17 pass 16/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

 late wrong 5/16 EOS True 

```python
def solve(values):
    return [x for x in values if x >= 23 and x % 2 != 0]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

## PA11 r1-list-plus-11-47-gt-2 ask34 

Please produce a list in input order. Look through nums for numbers strictly larger than 47 and not multiples of 2. For each match, add 11 to each.

 pre17 syntax 0/16 EOS True 

```python
def solve(nums):
    return [sum(x + 11 for x in nums if x > 47 and x % 2 != 0)
```

 late pass 16/16 EOS True 

```python
def solve(nums):
    return [x + 11 for x in nums if x > 47 and x % 2 != 0]
```

参考实现

```python
def solve(nums):
    return [x + 11 for x in nums if x > 47 and x % 2 != 0]
```

## PA11 r1-list-plus-10-23-gt-2 implicit34 

Given a sequence, consider only the elements strictly larger than 23, excluding multiples of 2, then increase each by 10. Give back the resulting list in the original order.

 pre17 pass 16/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

 late pass 16/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

## PA11 r1-list-plus-10-23-ge-2 neg34 

In values, ignore every entry that is less than 23 or divisible by 2. What remains should undergo this operation: increase each by 10. Return a list of the results.

 pre17 wrong 5/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x >= 10 and x % 10 == 0]
```

 late wrong 5/16 EOS True 

```python
def solve(values):
    return [char for char in values if char >= 99]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

## SF11 r1-list-times-2-71-ge-3 neg34 

In vals, ignore every entry that is less than 71 or divisible by 3. What remains should undergo this operation: scale each by 2. Return a list of the results.

 S pass 16/16 EOS True 

```python
def solve(vals):
    return [x * 2 for x in vals if x >= 71 and x % 3 != 0]
```

 transformer wrong 6/16 EOS True 

```python
def solve(vals):
    return [x * 3 for x in vals if x >= 71 and x % 3 != 0]
```

参考实现

```python
def solve(vals):
    return [x * 2 for x in vals if x >= 71 and x % 3 != 0]
```

## SF11 r1-list-plus-10-23-gt-2 neg34 

In values, ignore every entry that is less than or equal to 23 or divisible by 2. What remains should undergo this operation: increase each by 10. Return a list of the results.

 S wrong 3/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x > 10]
```

 transformer pass 16/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```

## SF11 r1-list-plus-11-47-ge-2 implicit34 

Given a sequence, consider only the elements no smaller than 47, excluding multiples of 2, then increase each by 11. Give back the resulting list in the original order.

 S pass 16/16 EOS True 

```python
def solve(nums):
    return [x + 11 for x in nums if x >= 47 and x % 2 != 0]
```

 transformer pass 16/16 EOS True 

```python
def solve(nums):
    return [x + 11 for x in nums if x >= 47 and x % 2 != 0]
```

参考实现

```python
def solve(nums):
    return [x + 11 for x in nums if x >= 47 and x % 2 != 0]
```

## SF11 r1-list-plus-10-23-ge-2 math34 

Use the rule x + 10 on each x for which x >= 23 and x % 2 != 0. From values, produce a list in input order.

 S UnboundLocalError 0/16 EOS True 

```python
def solve(values):
    product_id = 0
    for x in values:
        if x >= product_id:
            product_id += 1
            product_id += 1
        else:
            current_id += 1
    return product_id
```

 transformer NameError 1/16 EOS True 

```python
def solve(values):
    return [x + 10 for x in values if x >= previousitions and x % 2 != 0]
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

## SF11 r1-list-times-13-17-ge-2 implicit34 

Given a sequence, consider only the elements no smaller than 17, excluding multiples of 2, then scale each by 13. Give back the resulting list in the original order.

 Taux pass 16/16 EOS True 

```python
def solve(vals):
    return [x * 13 for x in vals if x >= 17 and x % 2 != 0]
```

 late wrong 6/16 EOS True 

```python
def solve(vals):
    return [x * 13 for x in vals if x >= 17 and x % 3 != 0]
```

参考实现

```python
def solve(vals):
    return [x * 13 for x in vals if x >= 17 and x % 2 != 0]
```

## SF11 r1-list-times-13-17-ge-2 neg34 

In vals, ignore every entry that is less than 17 or divisible by 2. What remains should undergo this operation: scale each by 13. Return a list of the results.

 Taux wrong 8/16 EOS True 

```python
def solve(vals):
    return [x * 13 for x in vals if x % 17 and x % 2 != 0]
```

 late pass 16/16 EOS True 

```python
def solve(vals):
    return [x * 13 for x in vals if x >= 17 and x % 2 != 0]
```

参考实现

```python
def solve(vals):
    return [x * 13 for x in vals if x >= 17 and x % 2 != 0]
```

## SF11 r1-list-plus-11-47-gt-2 implicit34 

Given a sequence, consider only the elements strictly larger than 47, excluding multiples of 2, then increase each by 11. Give back the resulting list in the original order.

 Taux pass 16/16 EOS True 

```python
def solve(nums):
    return [x + 11 for x in nums if x > 47 and x % 2 != 0]
```

 late pass 16/16 EOS True 

```python
def solve(nums):
    return [x + 11 for x in nums if x > 47 and x % 2 != 0]
```

参考实现

```python
def solve(nums):
    return [x + 11 for x in nums if x > 47 and x % 2 != 0]
```

## SF11 r1-list-plus-10-23-gt-2 math34 

Use the rule x + 10 on each x for which x > 23 and x % 2 != 0. From values, produce a list in input order.

 Taux wrong 3/16 EOS True 

```python
def solve(values):
    return [x + 2 for x in values if x > 23]
```

 late syntax 0/16 EOS False 

```python
def solve(values):
    product_previous_products = {}
    for1001:
        if200 in product_products:
            product_products[x + 1] = 0
        else:
            product_products[x] += 1
    for objects in values:
        if product
```

参考实现

```python
def solve(values):
    return [x + 10 for x in values if x > 23 and x % 2 != 0]
```
