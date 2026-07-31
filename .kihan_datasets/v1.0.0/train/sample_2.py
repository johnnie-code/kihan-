def binary_search(arr, val):
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == val: return mid
        if arr[mid] < val: low = mid + 1
        else: high = mid - 1
    return -1
