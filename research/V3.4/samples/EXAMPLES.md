# 原始生成与逐例核验

按诊断价值选择，不能据此估计频率。每组的原始输出、完整测试和所有失败输入见 [JSONL](generation_samples.jsonl)。用冻结的 V2 隔离判分器按单个用例重新执行，逐组核对通过数。函数签名由提示提供。下方显示每版第一个失败用例，全部通过时显示一条成功用例。

## 01 · V2 · A · A04

> Return the sum of values plus 3 for elements of data that are less than 11.

签名 `def solve(data):`　[成对输出](../raw/v2-audit/observed/predictions.jsonl) · [完整单测](../raw/v2-audit/suite.jsonl)

**LateBind　10/32**

```python
def solve(data):
    return sum(x + 3 for x in data if x < 3)
```

失败用例 7，`solve(*([5, 3, 1, 4],))` 应得 `25`，判定为 `wrong`。

**Transformer　10/32**

```python
def solve(data):
    return sum(x + 3 for x in data if x < 3)
```

失败用例 7，`solve(*([5, 3, 1, 4],))` 应得 `25`，判定为 `wrong`。

**参考实现**

```python
def solve(data):
    return sum(x + 3 for x in data if x < 11)
```

两者都把增量 3 也当成阈值，漏掉 3 到 10。与后面的 V3.4 记录对照。

## 02 · V30 · composition · r1-sum-times-3-17-gt-3

> Return the sum of values times 3 for elements of items that are greater than 17 and not divisible by 3.

签名 `def solve(items):`　[成对输出](../raw/formal-s2702-5m/v30-tests/candidate-dev-snapshot-5001746.jsonl) · [完整单测](../raw/r1-v1/dev-r1.jsonl)

**LateBind　16/16**

```python
def solve(items):
    return sum(x * 3 for x in items if x > 17 and x % 3 != 0)
```

全部通过。例如 `solve(*([],))` 得到 `0`。

**Transformer　16/16**

```python
def solve(items):
    return sum(x * 3 for x in items if x > 17 and x % 3 != 0)
```

全部通过。例如 `solve(*([],))` 得到 `0`。

**参考实现**

```python
def solve(items):
    return sum(x * 3 for x in items if x > 17 and x % 3 != 0)
```

两版都保留严格大于、不可整除、乘法和求和，属于限定运算的未见组合。

## 03 · V30 · rename · r1-list-plus-10-23-ge-2

> Return a list of values plus 10 for elements of held_values_q that are at least 23 and not divisible by 2.

签名 `def solve(held_values_q):`　[成对输出](../raw/formal-s2702-5m/v30-tests/candidate-dev-snapshot-5001746.jsonl) · [完整单测](../raw/r1-v1/dev-r1.jsonl)

**LateBind　0/16**

```python
def solve(held_values_q):
    return [x for x in vals if x >= 23 and x % 2 != 0]
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `NameError`。

**Transformer　0/16**

```python
def solve(held_values_q):
    return [x + 2 for x in vals if x >= 23 and x % 2 != 0]
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `NameError`。

**参考实现**

```python
def solve(held_values_q):
    return [x + 10 for x in held_values_q if x >= 23 and x % 2 != 0]
```

两者都读了未定义的 vals。LateBind 还少了增量，另一版用错增量。

## 04 · V31 · rename · r1-list-plus-10-23-ge-2

> Return a list of values plus 10 for elements of held_values_q that are at least 23 and not divisible by 2.

签名 `def solve(held_values_q):`　[成对输出](../raw/formal-s2702-5m/v31-tests/span-dev-snapshot-5001746.jsonl) · [完整单测](../raw/r1-v1/dev-r1.jsonl)

**LateBind　0/16**

```python
def solve(held_values_q):
    return [x + 10 for x in values if x >= max_values]
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `NameError`。

**Transformer　0/16**

```python
def solve(held_values_q):
    return [x + 2 for x in vals if x >= 23 and x % 2 != 0]
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `NameError`。

**参考实现**

```python
def solve(held_values_q):
    return [x + 10 for x in held_values_q if x >= 23 and x % 2 != 0]
```

跨度槽仍然产生未定义名字。Transformer 输出与 V3.0 同题一致。

## 05 · V32 · rename · r1-list-plus-10-23-ge-2

> Return a list of values plus 10 for elements of held_values_q that are at least 23 and not divisible by 2.

签名 `def solve(held_values_q):`　[成对输出](../raw/v32-100m/scores/long-dev32.jsonl) · [完整单测](../raw/v32-100m/dev32.jsonl)

**LateBind　16/16**

```python
def solve(held_values_q):
    return [x + 10 for x in held_values_q if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　16/16**

```python
def solve(held_values_q):
    return [x + 10 for x in held_values_q if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**参考实现**

```python
def solve(held_values_q):
    return [x + 10 for x in held_values_q if x >= 23 and x % 2 != 0]
```

两者都能展开相同的形参引用，改名成功。训练量和数据也发生了变化。

## 06 · V30 · rewrite · r1-list-plus-10-23-ge-2

> Keep only entries of values that are at least 23 and not divisible by 2. Give a list of values plus 10.

签名 `def solve(values):`　[成对输出](../raw/formal-s2702-5m/v30-tests/candidate-dev-snapshot-5001746.jsonl) · [完整单测](../raw/r1-v1/dev-r1.jsonl)

**LateBind　16/16**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　16/16**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**参考实现**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

把筛选放在句首，两者都能正确生成。

## 07 · V32 · rewrite · r1-list-plus-10-23-ge-2

> Keep only entries of values that are at least 23 and not divisible by 2. Give a list of values plus 10.

签名 `def solve(values):`　[成对输出](../raw/v32-100m/scores/long-dev32.jsonl) · [完整单测](../raw/v32-100m/dev32.jsonl)

**LateBind　1/16**

```python
def solve(values):
    result = []
    for number in values:
        if number % 2 == 0:
            result.append(number)
    return result
```

失败用例 2，`solve(*([22],))` 应得 `[]`，判定为 `wrong`。

**Transformer　1/16**

```python
def solve(values):
    return [x + 2 for x in values if x % 2 == 0]
```

失败用例 2，`solve(*([22],))` 应得 `[]`，判定为 `wrong`。

**参考实现**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

与 V3.0 同题对比明显退化。两版筛出了偶数，丢掉阈值，增量也不对。

## 08 · V34 · rewrite · r1-list-plus-10-23-ge-2

> Keep only entries of values that are at least 23 and not divisible by 2. Give a list of values plus 10.

签名 `def solve(values):`　[成对输出](../raw/v34-100m/scores/long-dev32.jsonl) · [完整单测](../raw/v34-100m/dev32.jsonl)

**LateBind　16/16**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　16/16**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**参考实现**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

同题恢复，已见同类训练改写，属于回归结果。

## 09 · V30 · family · lag-2-sum-list

> For each index i where both entries exist, compute the sum of nums[i] and nums[i + 2]. Return these results as a list in index order.

签名 `def solve(nums):`　[成对输出](../raw/formal-s2702-5m/v30-tests/candidate-dev-snapshot-5001746.jsonl) · [完整单测](../raw/r1-v1/dev-r1.jsonl)

**LateBind　1/16**

```python
def solve(nums):
    return [nums[i] for i in range(len(nums))]
```

失败用例 2，`solve(*([-8],))` 应得 `[]`，判定为 `wrong`。

**Transformer　0/16**

```python
def solve(nums):
    return sum(nums[i] for i in range(len(nums) - 1))
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `wrong`。

**参考实现**

```python
def solve(nums):
    return [a + b for a, b in zip(nums, nums[2:])]
```

LateBind 只抄回原列表，Transformer 只求和，均未构造偏移配对。

## 10 · V32 · family · lag-2-sum-list

> For each index i where both entries exist, compute the sum of nums[i] and nums[i + 2]. Return these results as a list in index order.

签名 `def solve(nums):`　[成对输出](../raw/v32-100m/scores/long-dev32.jsonl) · [完整单测](../raw/v32-100m/dev32.jsonl)

**LateBind　16/16**

```python
def solve(nums):
    return [a + b for a, b in zip(nums, nums[2:])]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　16/16**

```python
def solve(nums):
    return [a + b for a, b in zip(nums, nums[2:])]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**参考实现**

```python
def solve(nums):
    return [a + b for a, b in zip(nums, nums[2:])]
```

两版都采用切片加 zip 实现偏移配对。新增了相关步长和配对训练。

## 11 · V33 · new-reverse · r1-list-plus-10-23-ge-2

> I need a list of values plus 10. Choose those entries of values that are at least 23 and not divisible by 2.

签名 `def solve(values):`　[成对输出](../raw/v33-100m/scores/long-new33.jsonl) · [完整单测](../raw/v33-100m/new33.jsonl)

**LateBind　5/16**

```python
def solve(values):
    return [num for num in values if num % 2 != 0]
```

失败用例 3，`solve(*([23],))` 应得 `[33]`，判定为 `wrong`。

**Transformer　0/16**

```python
def solve(values):
    return sum(x + 10 for x in values if x >= 23 and x % 2 != 0)
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `wrong`。

**参考实现**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

LateBind 只保留奇数，漏掉阈值与加法。Transformer 算对元素却把列表求和。

## 12 · V34 · A · A04

> Return the sum of values plus 3 for elements of data that are less than 11.

签名 `def solve(data):`　[成对输出](../raw/v34-100m/scores/long-reg32.jsonl) · [完整单测](../raw/v34-100m/reg32.jsonl)

**LateBind　32/32**

```python
def solve(data):
    return sum(x + 3 for x in data if x < 11)
```

全部通过。例如 `solve(*([],))` 得到 `0`。

**Transformer　1/32**

```python
def solve(data):
    return sum(x + 11 for x in data if x < 11)
```

失败用例 2，`solve(*([0],))` 应得 `3`，判定为 `wrong`。

**参考实现**

```python
def solve(data):
    return sum(x + 3 for x in data if x < 11)
```

相对 V2，LateBind 同时选对增量和阈值，Transformer 把阈值也作为增量。

## 13 · V34 · B · B18

> Slice data with start 1 and step 3. Return a list of squares of that slice.

签名 `def solve(data):`　[成对输出](../raw/v34-100m/scores/long-reg32.jsonl) · [完整单测](../raw/v34-100m/reg32.jsonl)

**LateBind　32/32**

```python
def solve(data):
    return [x * x for x in data[1::3]]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　4/32**

```python
def solve(data):
    return [x * x for x in data if x > 65]
```

失败用例 5，`solve(*([1, 1],))` 应得 `[1]`，判定为 `wrong`。

**参考实现**

```python
def solve(data):
    return [x * x for x in data[1::3]]
```

LateBind 先切片再平方，Transformer 以无关的阈值过滤代替切片。

## 14 · V34 · C · C06

> Return a list of widths of all consecutive pairs in nums. A width is the absolute difference.

签名 `def solve(nums):`　[成对输出](../raw/v34-100m/scores/long-reg32.jsonl) · [完整单测](../raw/v34-100m/reg32.jsonl)

**LateBind　32/32**

```python
def solve(nums):
    result = []
    for i in range(len(nums) - 1):
        result.append(abs(nums[i] - nums[i + 1]))
    return result
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　0/32**

```python
def solve(nums):
    if len(nums) < 2:
        return 0
    res = 0
    for i in range(len(nums) - 1):
        for j in range(i + 1, len(nums)):
            if abs(nums[i] - nums[j]) == 1:
                res += 1
    return res
```

失败用例 1，`solve(*([],))` 应得 `[]`，判定为 `wrong`。

**参考实现**

```python
def solve(nums):
    return [abs(a-b) for a,b in zip(nums,nums[1:])]
```

LateBind 用相邻下标循环，和参考 zip 实现不同但通过。Transformer 统计差为一的所有配对，返回标量。

## 15 · V34 · math34 · r1-list-times-12-17-ge-0

> Use the rule x * 12 on each x for which x >= 17. From vals, produce a list in input order.

签名 `def solve(vals):`　[成对输出](../raw/v34-100m/scores/long-novel34.jsonl) · [完整单测](../raw/v34-100m/novel34.jsonl)

**LateBind　16/16**

```python
def solve(vals):
    return [x * 12 for x in vals if x >= 17]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**Transformer　2/16**

```python
def solve(vals):
    return [x for x in vals if x >= 17]
```

失败用例 3，`solve(*([17],))` 应得 `[204]`，判定为 `wrong`。

**参考实现**

```python
def solve(vals):
    return [x * 12 for x in vals if x >= 17]
```

Transformer 漏乘 12。LateBind 计划最高概率为减法和小于，实际却写对了乘法和大于等于。

## 16 · V34 · neg34 · r1-list-plus-10-23-ge-2

> In values, ignore every entry that is less than 23 or divisible by 2. What remains should undergo this operation: increase each by 10. Return a list of the results.

签名 `def solve(values):`　[成对输出](../raw/v34-100m/scores/long-novel34.jsonl) · [完整单测](../raw/v34-100m/novel34.jsonl)

**LateBind　5/16**

```python
def solve(values):
    return [x + 2 for x in values if x % 10 == 0]
```

失败用例 3，`solve(*([23],))` 应得 `[33]`，判定为 `wrong`。

**Transformer　16/16**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

全部通过。例如 `solve(*([],))` 得到 `[]`。

**参考实现**

```python
def solve(values):
    return [x + 10 for x in values if x >= 23 and x % 2 != 0]
```

LateBind 把增量与除数错置并漏了阈值，Transformer 正确处理了否定条件。

## 17 · V34 · h3-indexed_gather · H3-009

> List the entries of nums at zero-based indices ids, in the given order, with each value doubled.

签名 `def solve(nums, ids):`　[成对输出](../raw/v34-100m/scores/long-h3.jsonl) · [完整单测](../raw/v34-100m/h3.jsonl)

**LateBind　0/32**

```python
def solve(nums, ids):
    return [i * 2 for i in range(1, nums + 1) if i < len(nums)]
```

失败用例 1，`solve(*([], []))` 应得 `[]`，判定为 `TypeError`。

**Transformer　2/32**

```python
def solve(nums, ids):
    return [i * 2 for i in range(6, len(nums)) if nums[i] != 0]
```

失败用例 3，`solve(*([2], [0]))` 应得 `[4]`，判定为 `wrong`。

**参考实现**

```python
def solve(nums, ids):
    return [2 * nums[i] for i in ids]
```

两版都没有按 ids 读取。LateBind 还尝试把列表与整数相加。

## 18 · V34 · h3-center_deviation · H3-033

> Subtract center from each entry of nums. Return the list of absolute values of the results.

签名 `def solve(nums, center):`　[成对输出](../raw/v34-100m/scores/long-h3.jsonl) · [完整单测](../raw/v34-100m/h3.jsonl)

**LateBind　2/32**

```python
def solve(nums, center):
    return [abs(num) for num in nums if num >= center]
```

失败用例 3，`solve(*([-2], 1))` 应得 `[3]`，判定为 `wrong`。

**Transformer　1/32**

```python
def solve(nums, center):
    return [abs(x) for x in nums if x > 0]
```

失败用例 2，`solve(*([0], 0))` 应得 `[0]`，判定为 `wrong`。

**参考实现**

```python
def solve(nums, center):
    return [abs(x - center) for x in nums]
```

LateBind 把 center 当阈值，Transformer 完全忽略 center。两者都没有先减去中心值。
