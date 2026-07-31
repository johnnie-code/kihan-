using System;
using System.Linq;
using System.Collections.Generic;

public class Queries {
    public static List<int> GetEvenNumbers(List<int> numbers) {
        return numbers.Where(n => n % 2 == 0).ToList();
    }
}
