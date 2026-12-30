window.CH02X1 = {
  "unit": "ch02x1",
  "date": "2026-12-07",
  "t_2a5": 2,
  "c_2a6": 8,
  "summary_rows": [
    {
      "ex": "2A.1-2A.3",
      "topic": "Four-Vector Spanning List for {x+y+z=0}, Consecutive Differences v_1-v_2..v_4 & Prefix Sums w_k = v_1+...+v_k",
      "result": "2A.1 (1,-1,0),(1,0,-1),(0,1,-1),(2,-1,-1); 2A.2 true (back-addition recovers v_3,v_2,v_1); 2A.3 v_k = w_k - w_{k-1}"
    },
    {
      "ex": "2A.4",
      "topic": "Characterizing Linear Independence for Lists of Length One and Lists of Length Two",
      "result": "Length 1 indep <=> v != 0 (0v=0 vs 1*0=0); Length 2 indep <=> neither vector is a scalar multiple of the other"
    },
    {
      "ex": "2A.5-2A.6",
      "topic": "Parameter Thresholds for Linear Dependence in R^3 and F^3",
      "result": "2A.5 unique t = 2 via (5,9,2) = 3(3,1,4) - 2(2,-3,5); 2A.6 dependent iff c = 8 via (7,3,8) = 2(2,3,1) + 3(1,-1,2)"
    },
    {
      "ex": "2A.7",
      "topic": "Field Sensitivity of Linear Independence: 1 + i, 1 - i in C Over R vs Over C",
      "result": "Independent over R (a+b=0, a-b=0 => a=b=0), but dependent over C since 1*(1-i) + i*(1+i) = 0"
    },
    {
      "ex": "2A.8-2A.10",
      "topic": "Preserving Linear Independence Under Differences, Elementary Operation 5v_1 - 4v_2, and Nonzero Scaling lambda != 0",
      "result": "2A.8 true (a_1=0 -> a_2=0 -> a_3=0 -> a_4=0); 2A.9 true (5a_1 = 0 => a_1 = 0); 2A.10 true (divide by lambda != 0)"
    }
  ]
};
