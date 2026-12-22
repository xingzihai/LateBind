# 自由生成对读

以下为冻结终点单次贪心输出。索引从零开始，失败用例给出输入和预期结果。词元与代码可用 judge.py 复核。

## LV · 近迁移双向通过

[原始记录](scores/mix-3711-LV-confirm.jsonl)，索引 0、1。

**SOURCE** · confirm-near-0000-0-0

For each y in nums, set x = y + 7. Test y, not x. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if x >= 78 and x % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 9.112，两候选平均对数概率 -0.000、-0.179。

**TRANSFORMED** · confirm-near-0000-0-1

For each y in nums, set x = y + 7. Test x, not y. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if y >= 78 and y % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 8.253，两候选平均对数概率 -0.000、-0.162。

## LV · 跨模板时偏好正确候选但自由生成失败

[原始记录](scores/mix-3711-LV-confirm.jsonl)，索引 1440、1441。

**SOURCE** · confirm-family-0004-0-0

Let y range over nums. Define x as y * 4. Use y instead of x for the check. Discard x when the checked value is below 54 or divisible by 5. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 4
        if x >= 54 and x % 5 != 0:
            out.append(y)
    return out
~~~

12/18，wrong，首个反例输入 `([54, 54, 55, 53],)`，预期 `[216, 216]`。首分歧正确减反向 5.860，两候选平均对数概率 -0.171、-0.298。

**TRANSFORMED** · confirm-family-0004-0-1

Let y range over nums. Define x as y * 4. Use x instead of y for the check. Discard x when the checked value is below 54 or divisible by 5. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 4
        if x >= 54 and x % 5 != 0:
            out.append(y)
    return out
~~~

7/18，wrong，首个反例输入 `([54, 54, 55, 53],)`，预期 `[216, 216, 212]`。首分歧正确减反向 -4.301，两候选平均对数概率 -0.263、-0.170。

## TV · 近迁移双向通过

[原始记录](scores/mix-3711-TV-confirm.jsonl)，索引 0、1。

**SOURCE** · confirm-near-0000-0-0

For each y in nums, set x = y + 7. Test y, not x. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if x >= 78 and x % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 15.001，两候选平均对数概率 -0.000、-0.462。

**TRANSFORMED** · confirm-near-0000-0-1

For each y in nums, set x = y + 7. Test x, not y. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if y >= 78 and y % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 15.301，两候选平均对数概率 -0.000、-0.307。

## TV · 跨模板时偏好正确候选但自由生成失败

[原始记录](scores/mix-3711-TV-confirm.jsonl)，索引 1520、1521。

**SOURCE** · confirm-family-0014-0-0

Use y instead of x for the check. Discard x when the checked value is < 84 or it % 5 == 0. Let y range over nums. Define x as y + 7. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if x >= 84:
            out.append(y)
    return out
~~~

15/18，wrong，首个反例输入 `([84, 84, 85, 83],)`，预期 `[91, 91]`。首分歧正确减反向 2.921，两候选平均对数概率 -0.033、-0.097。

**TRANSFORMED** · confirm-family-0014-0-1

Use x instead of y for the check. Discard x when the checked value is < 84 or it % 5 == 0. Let y range over nums. Define x as y + 7. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if x >= 84:
            out.append(y)
    return out
~~~

11/18，wrong，首个反例输入 `([-12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180],)`，预期 `[84, 86, 87, 88, 89, 91, 92, 93, 94, 96, 97, 98, 99, 101, 102, 103, 104, 106, 107, 108, 109, 111, 112, 113, 114, 116, 117, 118, 119, 121, 122, 123, 124, 126, 127, 128, 129, 131, 132, 133, 134, 136, 137, 138, 139, 141, 142, 143, 144, 146, 147, 148, 149, 151, 152, 153, 154, 156, 157, 158, 159, 161, 162, 163, 164, 166, 167, 168, 169, 171, 172, 173, 174, 176, 177, 178, 179, 181, 182, 183, 184, 186, 187]`。首分歧正确减反向 -1.939，两候选平均对数概率 -0.072、-0.030。

## LD · 近迁移双向通过

[原始记录](scores/mix-3711-LD-confirm.jsonl)，索引 0、1。

**SOURCE** · confirm-near-0000-0-0

For each y in nums, set x = y + 7. Test y, not x. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if x >= 78 and x % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 10.084，两候选平均对数概率 -0.000、-0.198。

**TRANSFORMED** · confirm-near-0000-0-1

For each y in nums, set x = y + 7. Test x, not y. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if y >= 78 and y % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 10.574，两候选平均对数概率 -0.000、-0.207。

## LD · 跨模板时偏好正确候选但自由生成失败

[原始记录](scores/mix-3711-LD-confirm.jsonl)，索引 1444、1445。

**SOURCE** · confirm-family-0004-2-0

Let y range over nums. Define x as y * 4. Use y instead of x for the check. Discard x when the checked value is < 54 or it % 5 == 0. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 5
        if y >= 54 and y % 5 != 0:
            out.append(y)
    return out
~~~

10/18，wrong，首个反例输入 `([54, 54, 55, 53],)`，预期 `[216, 216]`。首分歧正确减反向 -9.459，两候选平均对数概率 -0.507、-0.300。

**TRANSFORMED** · confirm-family-0004-2-1

Let y range over nums. Define x as y * 4. Use x instead of y for the check. Discard x when the checked value is < 54 or it % 5 == 0. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 5
        if y >= 54 and y % 5 != 0:
            out.append(y)
    return out
~~~

7/18，wrong，首个反例输入 `([54, 54, 55, 53],)`，预期 `[216, 216, 212]`。首分歧正确减反向 13.295，两候选平均对数概率 -0.271、-0.560。

## TD · 近迁移双向通过

[原始记录](scores/mix-3711-TD-confirm.jsonl)，索引 0、1。

**SOURCE** · confirm-near-0000-0-0

For each y in nums, set x = y + 7. Test y, not x. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if x >= 78 and x % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 11.822，两候选平均对数概率 -0.000、-0.232。

**TRANSFORMED** · confirm-near-0000-0-1

For each y in nums, set x = y + 7. Test x, not y. Keep x if the tested value is at least 78 and not divisible by 5. Return the sum of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 7
        if y >= 78 and y % 5 != 0:
            out.append(y)
    return sum(out)
~~~

18/18，pass。首分歧正确减反向 10.393，两候选平均对数概率 -0.000、-0.204。

## TD · 跨模板时偏好正确候选但自由生成失败

[原始记录](scores/mix-3711-TD-confirm.jsonl)，索引 1444、1445。

**SOURCE** · confirm-family-0004-2-0

Let y range over nums. Define x as y * 4. Use y instead of x for the check. Discard x when the checked value is < 54 or it % 5 == 0. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 4
        if x >= 54 and x % 5 != 0:
            out.append(y)
    return out
~~~

12/18，wrong，首个反例输入 `([54, 54, 55, 53],)`，预期 `[216, 216]`。首分歧正确减反向 0.642，两候选平均对数概率 -0.054、-0.070。

**TRANSFORMED** · confirm-family-0004-2-1

Let y range over nums. Define x as y * 4. Use x instead of y for the check. Discard x when the checked value is < 54 or it % 5 == 0. Return a list of the kept values in input order.

~~~python
def solve(nums):
    out = []
    for x in nums:
        y = x + 4
        if x >= 54 and x % 5 != 0:
            out.append(y)
    return out
~~~

7/18，wrong，首个反例输入 `([54, 54, 55, 53],)`，预期 `[216, 216, 212]`。首分歧正确减反向 -2.506，两候选平均对数概率 -0.099、-0.041。
