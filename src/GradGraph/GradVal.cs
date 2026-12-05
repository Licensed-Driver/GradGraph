using System;
using System.Collections.Generic;
using System.Linq;
using MathNet.Numerics.LinearAlgebra;

namespace GradGraph
{
    /// <summary>
    /// A scalar that carries its exact gradient and Hessian through every operation (forward-mode automatic differentiation).
    /// Every operation returns a new GradVal with the value, gradient, and Hessian updated by the chain rule.
    /// GradVals with no gradient or Hessian (e.g. from a double) are treated as constants.
    /// </summary>
    public readonly struct GradVal
    {

        // The derivative of it's vector with respect to the initial value
        private readonly double[] _gradient;
        internal ReadOnlySpan<double> Gradient => _gradient;
        // The second derivative of it's vector with respect to the initial value
        private readonly double[] _hessian;    // n*n symmetric
        internal ReadOnlySpan<double> Hessian => _hessian;
        // Private constructor to copy over all values from another GradVal into a new one
        // DOES NOT CLONE
        // PRIVATE SO THIS ASSUMES YOUVE ALREADY ALLOCATED AND CLONED ARRAYS
        private GradVal(double value, double[] gradient, double[] hessian) => (Value, _gradient, _hessian) = (value, gradient, hessian);

        /// <summary>
        /// Double value of this GradVal.
        /// </summary>
        public double Value { get; }

        /// <summary>
        /// Retrives a copy of the gradient for this GradVal instance.
        /// </summary>
        /// <returns>A clone of the gradient vector</returns>
        public Vector<double> GetGradient() => _gradient == null ? null : Vector<double>.Build.DenseOfArray(_gradient);

        /// <summary>
        /// Retrieves a copy of the Hessian matrix for this GradVal instance.
        /// </summary>
        /// <returns>A clone of the Hessian matrix</returns>
        public Matrix<double> GetHessian() => _hessian == null ? null : Matrix<double>.Build.DenseOfColumnMajor(_gradient.Length, _gradient.Length, _hessian);

        /// <summary>
        /// The amount of inputs for this gradval.
        /// i.e. The number of variables this GradVal depends on, and the length of the gradient Vector.
        /// </summary>
        public int Length => _gradient?.Length ?? 0;

        /// <summary>
        /// Create a new GradVal that represents a constant with no gradient
        /// </summary>
        /// <param name="value">The constant</param>
        public GradVal(double value) => (Value, _gradient, _hessian) = (value, default, default);

        /// <summary>
        /// Creates a new GradVal.
        /// The value is selected as <paramref name="vals"/>[<paramref name="position"/>].
        /// The gradient and Hessian are created from <paramref name="vals"/>.
        /// </summary>
        /// <param name="vals">The vector this value is from (i.e. the values it depends on)</param>
        /// <param name="position">The position of this value in <paramref name="vals"/></param>
        public GradVal(IEnumerable<double> vals, int position) : 
            this(vals.ToArray(), position) {}

        /// <summary>
        /// Creates a new GradVal.
        /// The value is selected as <paramref name="vals"/>[<paramref name="position"/>].
        /// The gradient and Hessian are created from <paramref name="vals"/>.
        /// </summary>
        /// <param name="vals">The vector this value is from (i.e. the values it depends on)</param>
        /// <param name="position">The position of this value in <paramref name="vals"/></param>
        public GradVal(double[] vals, int position)
        {
            if (position >= vals.Length || position < 0) throw new IndexOutOfRangeException($"Position {position} is out of range for {vals.Length} values");
            Value = vals[position];
            _gradient = new double[vals.Length];   // All start at 0
            _gradient[position] = 1;    // Depends on itself
            _hessian = new double[vals.Length * vals.Length];   // All 0
        }

        /// <summary>
        /// Creates a new GradVal with <paramref name="value"/> at <paramref name="position"/> in a vector of <paramref name="size"/>
        /// </summary>
        /// <param name="value">The value of this GradVal, which is dependent on all variables in a vector of <paramref name="size"/></param>
        /// <param name="position">The position of <paramref name="value"/> within its source vector</param>
        /// <param name="size">The size of this GradVals source vector</param>
        /// <exception cref="IndexOutOfRangeException"></exception>
        public GradVal(double value, int position, int size)
        {
            if (position >= size || position < 0) throw new IndexOutOfRangeException($"Position {position} is out of range for {size} values");
            Value = value;
            _gradient = new double[size];
            _gradient[position] = 1;
            _hessian = new double[size * size];
        }

        /// <summary>
        /// Applies the chain rule for a scalar function with value f, derivative df, and second derivative d2f
        /// </summary>
        /// <param name="f">The value of the scalar function</param>
        /// <param name="df">The first derivative of the scalar function</param>
        /// <param name="d2f">The second derivative of the scalar function</param>
        /// <returns>A new GradVal with the value, gradient, and Hessian fully calculated during the forward computation.</returns>
        public GradVal Chain(double f, double df, double d2f)
        {
            // Hessian can't be null if gradient isn't null, and can't be defined if gradient isn't defined
            if (_gradient == null) return new GradVal(f, null, null);
            
            var retHess = new double[_gradient.Length * _gradient.Length];

            for (int i = 0; i < _gradient.Length; i++)
                for (int j = i; j < _gradient.Length; j++)
                    retHess[i * _gradient.Length + j] = retHess[j * _gradient.Length + i] = _gradient[i] * _gradient[j] * d2f + _hessian[i * _gradient.Length + j] * df;

            return new GradVal(f, Scale(_gradient, df), retHess);
        }

        /// <summary>
        /// Applies the chain rule for a scalar function with value f, derivative df, and second derivative d2f
        /// </summary>
        /// <param name="partials">The output value, first, and second derivatives of the function.</param>
        /// <returns>A new GradVal with the value, gradient, and Hessian fully calculated during the forward computation.</returns>
        public GradVal Chain(Partials1 partials) => Chain(partials.Value, partials.FirstDeriv, partials.SecondDeriv);

        /// <summary>
        /// Applies the chain rule for a univariate function that produces the output, first, and second derivatives stored in <paramref name="partials"/>
        /// </summary>
        /// <param name="val">The value passed through the function</param>
        /// <param name="partials">The resulting value, first, and second derivatives of the function</param>
        /// <returns>New GradVal that maintains exact gradient and Hessian</returns>
        public static GradVal Chain(GradVal val, Partials1 partials) => val.Chain(partials);

        /// <summary>
        /// Applies the chain rule for a bivariate function with value f, first derivatives dfa and dfb, and second derivative dfaa, dfbb, dfab.
        /// Two allocations.
        /// </summary>
        /// <param name="a">Left value of the function to be chained</param>
        /// <param name="b">Right value of the function to be chained</param>
        /// <param name="f">The output value of the bivariate function</param>
        /// <param name="dfa">Value of the derivative of f with respect to <paramref name="a"/></param>
        /// <param name="dfb">Value of the derivative of f with respect to <paramref name="b"/></param>
        /// <param name="dfaa">Value of the second derivative of f with respect to <paramref name="a"/> and <paramref name="a"/></param>
        /// <param name="dfbb">Value of the second derivative of f with respect to <paramref name="b"/> and <paramref name="b"/></param>
        /// <param name="dfab">Value of the second derivative of f with respect to <paramref name="a"/> and <paramref name="b"/></param>
        /// <returns>A new GradVal instance containing the correct value, gradient, and hessian.</returns>
        public static GradVal Chain2(GradVal a, GradVal b, double f, double dfa, double dfb, double dfaa, double dfbb, double dfab)
        {
            // Hessian can't be null if gradient isn't null, and chain returns null for constant, so double constant is handled
            if (a._gradient == null) return b.Chain(f, dfb, dfbb);
            if (b._gradient == null) return a.Chain(f, dfa, dfaa);

            if (a.Length != b.Length) throw new ArgumentException($"Cannot chain two GradVals from differing input spaces of size {a.Length} and {b.Length}");

            var n = a.Length;
            var retGrad = new double[n];
            var retHess = new double[n*n];

            // Compute the whole thang
            for (int i = 0; i < n; i++)
            {
                retGrad[i] = dfa * a._gradient[i] + dfb * b._gradient[i];
                for (int j = i; j < n; j++)
                {
                    var hessIndex = i * n + j;
                    var scaledHess = dfa * a._hessian[hessIndex] + dfb * b._hessian[hessIndex];
                    var aOuter = a._gradient[i] * a._gradient[j];
                    var bOuter = b._gradient[i] * b._gradient[j];
                    var abOuter = a._gradient[i] * b._gradient[j] + b._gradient[i] * a._gradient[j];
                    var scaledOuters = dfaa * aOuter + dfab * abOuter + dfbb * bOuter;
                    
                    retHess[hessIndex] = scaledHess + scaledOuters;
                    if (i != j) retHess[j * n + i] = retHess[hessIndex];    // So we don't waste an assignment on diagonal
                }
            }

            return new GradVal(f, retGrad, retHess);
        }

        /// <summary>
        /// Applies the chain rule for a bivariate function with value f, first derivatives dfa and dfb, and second derivative dfaa, dfbb, dfab.
        /// Two allocations.
        /// </summary>
        /// <param name="a">Left value of the function to be chained</param>
        /// <param name="b">Right value of the function to be chained</param>
        /// <param name="partials">Output value and partial derivatives of the function.</param>
        /// <returns>A new GradVal instance containing the correct value, gradient, and hessian.</returns>
        public static GradVal Chain2(GradVal a, GradVal b, Partials2 partials) =>
            Chain2(a, b, partials.Value, partials.FirstDerivs[0], partials.FirstDerivs[1], partials.SecondDeriv[0], partials.SecondDeriv[1], partials.SecondDeriv[2]);

        /// <summary>
        /// Apply chain rule to N input <paramref name="vals"/> for a function that results in <paramref name="partials"/>
        /// </summary>
        /// <param name="vals">The values that were passed into the function</param>
        /// <param name="partials">The output value, first, and second derivatives of the function in question.</param>
        /// <returns>A new GradVal containing the function outpu value, exact gradient, and exact Hessian.</returns>
        /// <exception cref="ArgumentException">Thrown if the amount of <paramref name="vals"/> doesn't match the input count of the function.</exception>
        internal static GradVal ChainN(ReadOnlySpan<GradVal> vals, PartialsN partials)
        {

            int k = partials.InputCount;
            if (vals.Length != k) throw new ArgumentException($"Expected {k} inputs, but got {vals.Length}");         
            int n = partials.Length;

            // Return constant for all constant input
            if (n == 0) return new GradVal(partials.Value);

            var retGrad = new double[n];
            var retHess = new double[n*n];
            int size = n * vals.Length;
            var w = size <= 256 ? stackalloc double[size] : new double[size];   // faster on stack but guard against overflow

            //ref once for better access
            var df = partials.FirstDerivs;
            var d2f = partials.SecondDerivs;

            // Calculate the term that doesn't depend on k in the hessian so we save some time
            // This specific equation is really annoying to try to understand from regular notation
            // the rest are fine, but this one is killing me
            // Okay so w is a set of the same number of vectors as vals
            // and each vector is of the same input space so partials.Length
            for (int i = 0; i < k; i++)
            {
                if (vals[i]._gradient == null) continue;
                for (int j=0; j < k; j++)
                {
                    var gj = vals[j]._gradient;
                    double fij = d2f[i * k + j];
                    if (gj == null || fij == 0) continue;
                    for (int q = 0; q < n; q++)
                        w[i * n + q] += fij * gj[q];
                }
            }

            // for each value, add it's part of the chain rule to the gradient and hessian
            for (int p = 0; p < n; p++)
            {
                // Only need this once so we do it before
                for (int i = 0; i < k; i++)
                {
                    // Just skip constants
                    if (vals[i].Length == 0) continue;
                    retGrad[p] += df[i] * vals[i]._gradient[p];
                }
                // This part is still kinda confusing to me but does seem correct
                for (int q = p; q < n; q++)
                {
                    double sum = 0;
                    for (int i = 0; i < k; i++)
                    {
                        // Just skip constants
                        if (vals[i].Length == 0) continue;
                        sum += df[i] * vals[i]._hessian[p * n + q]
                            + vals[i]._gradient[p] * w[i * n + q];
                    }
                    retHess[p * n + q] = retHess[q * n + p] = sum;
                }
            }

            return new GradVal(partials.Value, retGrad, retHess);
        }

        /// <summary>
        /// Calculate a new GradVal holding the Sine of this GradVal.
        /// Continues the gradient and Hessian through the first and second derivative of the Sine function.
        /// </summary>
        /// <returns>A new GradVal that contains the exact value, gradient, and Hessian of this GradVal sined</returns>
        public GradVal Sin() => Chain(Math.Sin(Value), Math.Cos(Value), -Math.Sin(Value));

        /// <summary>
        /// Calculate a new GradVal holding the Cosine of this GradVal.
        /// Continues the gradient and Hessian through the first and second derivative of the Cosin function.
        /// </summary>
        /// <returns>A new GradVal that contains the exact value, gradient, and Hessian of this GradVal Cosined</returns>
        public GradVal Cos() => Chain(Math.Cos(Value), -Math.Sin(Value), -Math.Cos(Value));

        /// <summary>
        /// Calculates a new GradVal holding the Tangent of this GradVal.
        /// COntinues the gradient and Hessian through the first and second derivative of the Tangent function.
        /// </summary>
        /// <returns>A new GradVal that contains the exact value, gradient, and Hessian of the Tangent of this GradVal</returns>
        public GradVal Tan()
        {
            var cos = Math.Cos(Value);
            var cos2 = cos*cos;
            var sec = 1/cos2;
            var tan = Math.Tan(Value);
            return Chain(tan, 1/cos2, 2*sec*tan);
        }

        /// <summary>
        /// Calculates the GradVal exponentiated
        /// </summary>
        /// <returns>e^GradVal</returns>
        public GradVal Exp()
        {
            var exp = Math.Exp(Value);
            return Chain(exp, exp, exp);
        }

        /// <summary>
        /// Calculate the natural logarithm of the GradVal
        /// </summary>
        /// <returns>GradVal containing logged value and corresponding gradient and Hessian</returns>
        /// <remarks>Returns NaN for x &lt; 0 and -inf at x == 0 to match Math.Log</remarks>
        public GradVal Log()
        {
            // IEEE mult more stable and cheaper than div so div once then mult
            var inv = 1/Value;
            return Chain(Math.Log(Value), inv, -(inv * inv));
        }

        /// <summary>
        /// Calculate the logarithm with base <paramref name="b"/> of the GradVal
        /// </summary>
        /// <returns>GradVal containing logged value and corresponding gradient and Hessian</returns>
        /// <remarks>Returns NaN for x &lt; 0 and -inf at x == 0 to match Math.Log</remarks>
        public GradVal Log(double b)
        {
            var lnBase = Math.Log(b);
            var denom = Value * lnBase; // Saves only one mult but why not right
            return Chain(Math.Log(Value)/lnBase, 1/denom, -1/(Value * denom));
        }

        /// <summary>
        /// Calculate the square root of the GradVal
        /// </summary>
        /// <returns>GradVal containing rooted value and corresponding gradient and Hessian</returns>
        /// <remarks>Returns NaN for x &lt; 0 to match Math.Sqrt. At x = 0 the value is 0 but the derivatives are infinite</remarks>
        public GradVal Sqrt()
        {
            var sqrt = Math.Sqrt(Value);
            return Chain(sqrt, 1/(2*sqrt), -1/(4*Value*sqrt));
        }

        /// <summary>
        /// Calculate the cube root of the GradVal
        /// </summary>
        /// <returns>GradVal containing rooted value and corresponding gradient and Hessian</returns>
        /// <remarks>Defined for negative values, matching Math.Cbrt. At x = 0 the value is 0 but the derivatives are infinite</remarks>
        public GradVal Cbrt()
        {
            var cbrt = Math.Cbrt(Value);
            var cbrtsqr = 3 * cbrt * cbrt;
            return Chain(cbrt, 1/cbrtsqr, -2/(cbrtsqr*cbrtsqr*cbrt));
        }

        /// <summary>
        /// Calculate the GradVal to the given <paramref name="power"/>
        /// </summary>
        /// <param name="power">Power to raise GradVal to</param>
        /// <returns>GradVal to the <paramref name="power"/></returns>
        /// <remarks>Negative bases work for integer powers. For non-integer powers they return NaN, matching Math.Pow</remarks>
        public GradVal Pow(double power) =>
            Chain(Math.Pow(Value, power), power * Math.Pow(Value, power-1), power*(power-1)*Math.Pow(Value, power-2));

        /// <summary>
        /// Calculate the square of the GradVal
        /// </summary>
        /// <returns>GradVal squared</returns>
        public GradVal Square() =>
            Chain(Value * Value, 2 * Value, 2);

        /// <summary>
        /// Calculate the reciprocal of the GradVal
        /// </summary>
        /// <returns>1/GradVal</returns>
        public GradVal Reciprocal() =>
            Chain(1/Value, -1/(Value * Value), 2/(Value * Value * Value));
        
        /// <summary>
        /// Calculate the ArcSin of GradVal
        /// </summary>
        /// <returns>GradVal containing ASin and respective gradient and Hessian</returns>
        /// <remarks>Returns NaN outside [-1, 1] to match Math.Asin. At x = +/-1 the derivatives are infinite</remarks>
        public GradVal Asin() =>
            Chain(Math.Asin(Value), 1/Math.Sqrt(1-Value*Value), Value/(Math.Pow(1-Value*Value, 3.0/2.0)));
        
        /// <summary>
        /// Calculate the ArcCos of GradVal
        /// </summary>
        /// <returns>GradVal containing ArcCos and respective gradient and Hessian</returns>
        /// <remarks>Returns NaN outside [-1, 1] to match Math.Acos. At x = +/-1 the derivatives are infinite</remarks>
        public GradVal Acos() =>
            Chain(Math.Acos(Value), -1/Math.Sqrt(1-Value*Value), -Value/Math.Pow(1-Value*Value, 3.0/2.0));

        /// <summary>
        /// Calculates the ArcTan of GradVal
        /// </summary>
        /// <returns>ArcTan and corresponding gradient and Hessian</returns>
        public GradVal Atan()
        {
            var valIncSqr = 1+Value*Value;
            return Chain(Math.Atan(Value), 1/valIncSqr, -2*Value/(valIncSqr*valIncSqr));
        }

        /// <summary>
        /// Calculates the hyperbolic Sine of the GradVal
        /// </summary>
        /// <returns>GradVal containing Sinh and corresponding gradient and Hessian</returns>
        public GradVal Sinh() =>
            Chain(Math.Sinh(Value), Math.Cosh(Value), Math.Sinh(Value));

        /// <summary>
        /// Calculates the hyperbolic Cosine of the GradVal
        /// </summary>
        /// <returns>GradVal containing Cosh and corresponding gradient and Hessian</returns>
        public GradVal Cosh() =>
            Chain(Math.Cosh(Value), Math.Sinh(Value), Math.Cosh(Value));

        /// <summary>
        /// Calculates the hyperbolic Tangent of the GradVal
        /// </summary>
        /// <returns>GradVal containing Tanh and corresponding gradient and Hessian</returns>
        public GradVal Tanh()
        {
            var tanh = Math.Tanh(Value);
            var tanhsqr = 1-tanh*tanh;
            return Chain(tanh, tanhsqr, -2*tanh*tanhsqr);
        }

        /// <summary>
        /// Calculates the logistic Sigmoid of the GradVal, 1 / (1 + e^-x)
        /// </summary>
        /// <returns>GradVal containing the Sigmoid and corresponding gradient and Hessian</returns>
        public GradVal Sigmoid()
        {
            var sig = 1/(1+Math.Exp(-Value));
            return Chain(sig, sig*(1-sig), sig*(1-sig)*(1-2*sig));
        }

        /// <summary>
        /// Calculates the Softplus of the GradVal, ln(1 + e^x)
        /// </summary>
        /// <returns>GradVal containing the Softplus and corresponding gradient and Hessian</returns>
        /// <remarks>Computed as max(x, 0) + ln(1 + e^-|x|) so large inputs don't overflow</remarks>
        public GradVal Softplus()
        {
            var sig = 1/(1+Math.Exp(-Value));
            return Chain(Math.Max(Value, 0) + Math.Log(1 + Math.Exp(-Math.Abs(Value))), sig, sig*(1-sig));   // So we don't overflow on bigger values
        }

        /// <summary>
        /// Calculate the GradVal to the given <paramref name="power"/>, where the power is also a GradVal
        /// </summary>
        /// <param name="power">Power to raise GradVal to</param>
        /// <returns>GradVal to the <paramref name="power"/> with gradient and Hessian carried through both</returns>
        /// <remarks>
        /// Negative bases are only differentiable for a constant integer power. With a varying power
        /// the derivatives are NaN, matching Math.Pow. A base of exactly 0 with a varying power also gives NaN derivatives.
        /// </remarks>
        public GradVal Pow(GradVal power)
        {
            double a = Value, b = power.Value;
            double lnA = Math.Log(a);
            double aPowB = Math.Pow(a, b);
            // Separate Pow calls instead of dividing by a, so a base of 0 stays exact
            double aPowBm1 = Math.Pow(a, b - 1);

            return Chain2(this, power,
                aPowB,
                b * aPowBm1, aPowB * lnA,
                b * (b - 1) * Math.Pow(a, b - 2), aPowB * lnA * lnA,
                aPowBm1 * (1 + b * lnA));
        }

        // All operations involving scalars
        /// <summary>
        /// Unary negative operator. Makes value negative, preserving gradient and Hessian
        /// </summary>
        /// <param name="a">GradVal to negate</param>
        /// <returns></returns>
        public static GradVal operator -(GradVal a) => new GradVal(-a.Value, Scale(a._gradient, -1), Scale(a._hessian, -1));
        /// <summary>
        /// Implicit cast operator from double to GradVal constant.
        /// Resulting GradVal does not contain a Gradient or Hessian, as it is assumed to be a constant.
        /// </summary>
        /// <param name="a">double to cast</param>
        public static implicit operator GradVal(double a) => new GradVal(a);

        /// <summary>
        /// Add a constant to the GradVal.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">GradVal to add to</param>
        /// <param name="b">Constant to be added</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from Constant addition</returns>
        public static GradVal operator +(GradVal a, double b) => new GradVal(a.Value+b, a._gradient, a._hessian);
        /// <summary>
        /// Add a constant to the GradVal.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">Constant to be added</param>
        /// <param name="b">GradVal to add to</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from Constant addition</returns>
        public static GradVal operator +(double a, GradVal b) => new GradVal(a + b.Value, b._gradient, b._hessian);

        /// <summary>
        /// Subtract a constant from the GradVal.
        /// Preserves accurate gradient and Hesssian.
        /// </summary>
        /// <param name="a">GradVal to be subtracted from</param>
        /// <param name="b">Constant to subtract</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from Constant subtraction</returns>
        public static GradVal operator -(GradVal a, double b) => new GradVal(a.Value-b, a._gradient, a._hessian);
        /// <summary>
        /// Subtract a GradVal from a constant.
        /// Preserves accurate gradient and Hesssian.
        /// </summary>
        /// <param name="a">Constant to be subtracted from</param>
        /// <param name="b">GradVal to subtract</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from Constant subtraction</returns>
        public static GradVal operator -(double a, GradVal b) => new GradVal(a - b.Value, Scale(b._gradient, -1), Scale(b._hessian, -1));

        /// <summary>
        /// Multiply a GradVal by a constant.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">GradVal to be scalar multiplied</param>
        /// <param name="b">Constant to multiply by</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from scalar multiplication</returns>
        public static GradVal operator *(GradVal a, double b) => new GradVal(a.Value * b, Scale(a._gradient, b), Scale(a._hessian, b));
        /// <summary>
        /// Multiply a GradVal by a constant.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">Constant to multiply by</param>
        /// <param name="b">GradVal to be scalar multiplied</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from scalar multiplication</returns>
        public static GradVal operator *(double a, GradVal b) => new GradVal(a * b.Value, Scale(b._gradient, a), Scale(b._hessian, a));

        /// <summary>
        /// Divide a GradVal by a constant.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">GradVal to be scalar divided</param>
        /// <param name="b">Constant to divide by</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from scalar division</returns>
        public static GradVal operator /(GradVal a, double b) => new GradVal(a.Value / b, Scale(a._gradient, 1 / b), Scale(a._hessian, 1 / b));
        /// <summary>
        /// Divide a GradVal by a constant.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">Constant to get divided</param>
        /// <param name="b">GradVal to divide by</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from scalar division</returns>
        public static GradVal operator /(double a, GradVal b) => b.Chain(a / b.Value, -a / (b.Value * b.Value), 2 * a / Math.Pow(b.Value, 3));

        /// <summary>
        /// Compare if the value of <paramref name="a"/> is greater than <paramref name="b"/>.
        /// </summary>
        /// <param name="a">GradVal to compare the value of</param>
        /// <param name="b">double to compare against</param>
        /// <returns>True if value of <paramref name="a"/> is greater than <paramref name="b"/></returns>
        public static bool operator >(GradVal a, double b) => a.Value > b;
        /// <summary>
        /// Compare if <paramref name="a"/> is greater than the value of <paramref name="b"/>.
        /// </summary>
        /// <param name="a">double to compare</param>
        /// <param name="b">GradVal to compare its value against</param>
        /// <returns>True if <paramref name="a"/> is greater than value of <paramref name="b"/></returns>
        public static bool operator >(double a, GradVal b) => a > b.Value;

        /// <summary>
        /// Compare if the value of <paramref name="a"/> is less than <paramref name="b"/>.
        /// </summary>
        /// <param name="a">GradVal to compare the value of</param>
        /// <param name="b">double to compare against</param>
        /// <returns>True if the value of <paramref name="a"/> is less than <paramref name="b"/></returns>
        public static bool operator <(GradVal a, double b) => a.Value < b;
        /// <summary>
        /// Compare if <paramref name="a"/> is less than the value of <paramref name="b"/>.
        /// </summary>
        /// <param name="a">double to compare</param>
        /// <param name="b">GradVal to compare its value against</param>
        /// <returns>True if <paramref name="a"/> is less than the value of <paramref name="b"/></returns>
        public static bool operator <(double a, GradVal b) => a < b.Value;

        /// <summary>
        /// Compare if the value of <paramref name="a"/> is equal to <paramref name="b"/>.
        /// </summary>
        /// <param name="a">GradVal to compare the value of</param>
        /// <param name="b">double to compare against</param>
        /// <returns>True if the value of <paramref name="a"/> is equal to <paramref name="b"/></returns>
        public static bool operator ==(GradVal a, double b) => a.Value == b;
        /// <summary>
        /// Compare if <paramref name="a"/> is equal to the value of <paramref name="b"/>.
        /// </summary>
        /// <param name="a">double to compare</param>
        /// <param name="b">GradVal to compare its value against</param>
        /// <returns>True if <paramref name="a"/> is equal to the value of <paramref name="b"/></returns>
        public static bool operator ==(double a, GradVal b) => a == b.Value;

        /// <summary>
        /// Compare if the value of <paramref name="a"/> is not equal to <paramref name="b"/>.
        /// </summary>
        /// <param name="a">GradVal to compare the value of</param>
        /// <param name="b">double to compare against</param>
        /// <returns>True if the value of <paramref name="a"/> is not equal to <paramref name="b"/></returns>
        public static bool operator !=(GradVal a, double b) => a.Value != b;
        /// <summary>
        /// Compare if <paramref name="a"/> is not equal to the value of <paramref name="b"/>.
        /// </summary>
        /// <param name="a">double to compare</param>
        /// <param name="b">GradVal to compare its value against</param>
        /// <returns>True if <paramref name="a"/> is not equal to the value of <paramref name="b"/></returns>
        public static bool operator !=(double a, GradVal b) => a != b.Value;

        /// <summary>
        /// Compare if the value of <paramref name="a"/> is less than or equal to <paramref name="b"/>.
        /// </summary>
        /// <param name="a">GradVal to compare the value of</param>
        /// <param name="b">double to compare against</param>
        /// <returns>True if the value of <paramref name="a"/> is less than or equal to <paramref name="b"/></returns>
        public static bool operator <=(GradVal a, double b) => a.Value <= b;
        /// <summary>
        /// Compare if <paramref name="a"/> is less than or equal to the value of <paramref name="b"/>.
        /// </summary>
        /// <param name="a">double to compare</param>
        /// <param name="b">GradVal to compare its value against</param>
        /// <returns>True if <paramref name="a"/> is less than or equal to the value of <paramref name="b"/></returns>
        public static bool operator <=(double a, GradVal b) => a <= b.Value;

        /// <summary>
        /// Compare if the value of <paramref name="a"/> is greater than or equal to <paramref name="b"/>.
        /// </summary>
        /// <param name="a">GradVal to compare the value of</param>
        /// <param name="b">double to compare against</param>
        /// <returns>True if the value of <paramref name="a"/> is greater than or equal to <paramref name="b"/></returns>
        public static bool operator >=(GradVal a, double b) => a.Value >= b;
        /// <summary>
        /// Compare if <paramref name="a"/> is greater than or equal to the value of <paramref name="b"/>.
        /// </summary>
        /// <param name="a">double to compare</param>
        /// <param name="b">GradVal to compare its value against</param>
        /// <returns>True if <paramref name="a"/> is greater than or equal to the value of <paramref name="b"/></returns>
        public static bool operator >=(double a, GradVal b) => a >= b.Value;

        // All operations involving two GradVals
        /// <summary>
        /// Add two GradVals.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to add</param>
        /// <param name="b">Right GradVal to add</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from addition</returns>
        public static GradVal operator +(GradVal a, GradVal b) => new GradVal(a.Value + b.Value, Add(a._gradient, b._gradient), Add(a._hessian, b._hessian));

        /// <summary>
        /// Subtract two GradVals.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">GradVal to get subtracted from</param>
        /// <param name="b">GradVal to subtract</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from subtraction</returns>
        public static GradVal operator -(GradVal a, GradVal b) => new GradVal(a.Value - b.Value, Sub(a._gradient, b._gradient), Sub(a._hessian, b._hessian));

        /// <summary>
        /// Multiply two GradVals.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to multiply</param>
        /// <param name="b">Right GradVal to multiply</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from multiplication</returns>
        public static GradVal operator *(GradVal a, GradVal b) => ValMultiply(a, b);

        /// <summary>
        /// Divide a GradVal by another GradVal.
        /// Preserves accurate gradient and Hessian.
        /// </summary>
        /// <param name="a">Numerator GradVal</param>
        /// <param name="b">Denominator GradVal</param>
        /// <returns>New GradVal with the value, gradient, and Hessian resulting from division</returns>
        public static GradVal operator /(GradVal a, GradVal b) => ValDivide(a, b);

        /// <summary>
        /// Compare whether the value of <paramref name="a"/> is greater than the value of <paramref name="b"/>.
        /// Does not compare gradient or Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to compare</param>
        /// <param name="b">Right GradVal to compare</param>
        /// <returns>True if value of <paramref name="a"/> is greater than the value of <paramref name="b"/></returns>
        public static bool operator >(GradVal a, GradVal b) => a.Value > b.Value;

        /// <summary>
        /// Compare whether the value of <paramref name="a"/> is less than the value of <paramref name="b"/>.
        /// Does not compare gradient or Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to compare</param>
        /// <param name="b">Right GradVal to compare</param>
        /// <returns>True if value of <paramref name="a"/> is less than the value of <paramref name="b"/></returns>
        public static bool operator <(GradVal a, GradVal b) => a.Value < b.Value;

        /// <summary>
        /// Compare whether the value of <paramref name="a"/> is equal to the value of <paramref name="b"/>.
        /// Does not compare gradient or Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to compare</param>
        /// <param name="b">Right GradVal to compare</param>
        /// <returns>True if value of <paramref name="a"/> is equal to the value of <paramref name="b"/></returns>
        public static bool operator ==(GradVal a, GradVal b) => a.Value == b.Value;

        /// <summary>
        /// Compare whether the value of <paramref name="a"/> is not equal to the value of <paramref name="b"/>.
        /// Does not compare gradient or Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to compare</param>
        /// <param name="b">Right GradVal to compare</param>
        /// <returns>True if value of <paramref name="a"/> is not equal to the value of <paramref name="b"/></returns>
        public static bool operator !=(GradVal a, GradVal b) => a.Value != b.Value;

        /// <summary>
        /// Compare whether the value of <paramref name="a"/> is less than or equal to the value of <paramref name="b"/>.
        /// Does not compare gradient or Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to compare</param>
        /// <param name="b">Right GradVal to compare</param>
        /// <returns>True if value of <paramref name="a"/> is less than or equal to the value of <paramref name="b"/></returns>
        public static bool operator <=(GradVal a, GradVal b) => a.Value <= b.Value;

        /// <summary>
        /// Compare whether the value of <paramref name="a"/> is greater than or equal to the value of <paramref name="b"/>.
        /// Does not compare gradient or Hessian.
        /// </summary>
        /// <param name="a">Left GradVal to compare</param>
        /// <param name="b">Right GradVal to compare</param>
        /// <returns>True if value of <paramref name="a"/> is greater than or equal to the value of <paramref name="b"/></returns>
        public static bool operator >=(GradVal a, GradVal b) => a.Value >= b.Value;

        /// <summary>
        /// Evaluate if given object is equivalent to this GradVal in all aspects.
        /// Is not equivalent to == as this compares value.
        /// </summary>
        /// <param name="obj">The object to compare against.</param>
        /// <returns>True if obj is a GradVal and has the same value, gradient, and hessian. False otherwise.</returns>
        public override bool Equals(object obj)
        {
            // Obviously they aren't equal if it isn't even a gradval
            if (obj is not GradVal other)
                return false;
            // Only true equal if everything is the same
            return Value.Equals(other.Value);
        }

        /// <summary>
        /// Get the hash for this GradVal.
        /// Hash preserves equivalence in value,
        /// i.e. GradVal1.Equals(GradVal2) = True => GradVal1.GetHashCode() == GradVal2.GetHashCode() = True
        /// </summary>
        /// <returns>Hash for this GradVal.</returns>
        public override int GetHashCode() =>
            Value.GetHashCode();

        /*
            Divide two GradVals.
            2 Allocation.
        */
        private static GradVal ValDivide(GradVal src1, GradVal src2)
        {
            var src1Null = src1._gradient == null;
            var src2Null = src2._gradient == null;

            if (src1Null && src2Null) return new GradVal(src1.Value / src2.Value);
            // Divide constant by non-constant
            if (src1Null) return src2.Chain(src1.Value / src2.Value, -src1.Value / (src2.Value * src2.Value), 2 * src1.Value / Math.Pow(src2.Value, 3));
            // Divide by constant
            if (src2Null) return new GradVal(src1.Value / src2.Value, Scale(src1._gradient, 1 / src2.Value), Scale(src1._hessian, 1 / src2.Value));

            int n = src1._gradient.Length;

            if (src1._gradient.Length != src2._gradient.Length) throw new ArgumentException($"Cannot divide GradVals from different input spaces of length {src1._gradient.Length} and {src2._gradient.Length}");

            var retGrad = new double[n];
            var retHess = new double[n * n];

            var f = 1 / src2.Value;
            var df = -1 / (src2.Value * src2.Value);
            var d2f = 2 * f * f * f;

            for (int i = 0; i < n; i++)
            {
                retGrad[i] = src1._gradient[i] * f + src2._gradient[i] * df * src1.Value;

                for (int j = i; j < n; j++)
                {
                    double src2Hess = src2._gradient[i] * src2._gradient[j] * d2f + src2._hessian[i * src2._gradient.Length + j] * df;
                    var combination = src1._hessian[i * n + j] * f + src2Hess * src1.Value;
                    var outerProd1 = src1._gradient[i] * src2._gradient[j] * df;
                    var outerProd2 = src2._gradient[i] * df * src1._gradient[j];
                    retHess[i * n + j] = retHess[j * n + i] = combination + outerProd1 + outerProd2;
                }
            }

            return new GradVal(src1.Value * f, retGrad, retHess);
        }

        /*
            Multiply two GradVals.
            2 Allocations.
        */
        private static GradVal ValMultiply(GradVal src1, GradVal src2)
        {
            var src1Null = src1._gradient == null;
            var src2Null = src2._gradient == null;

            if (src1Null && src2Null) return new GradVal(src1.Value * src2.Value);
            if (src1Null) return new GradVal(src1.Value * src2.Value, Scale(src2._gradient, src1.Value), Scale(src2._hessian, src1.Value));
            if (src2Null) return new GradVal(src2.Value * src1.Value, Scale(src1._gradient, src2.Value), Scale(src1._hessian, src2.Value));

            int n = src1._gradient.Length;

            if (src1._gradient.Length != src2._gradient.Length) throw new ArgumentException($"Cannot multiply GradVals from different input spaces of length {src1._gradient.Length} and {src2._gradient.Length}");

            var retGrad = new double[n];
            var retHess = new double[n * n];

            for (int i = 0; i < n; i++)
            {
                retGrad[i] = src1._gradient[i] * src2.Value + src2._gradient[i] * src1.Value;

                for (int j = i; j < n; j++)
                {
                    var combination = src1._hessian[i * n + j] * src2.Value + src2._hessian[i * n + j] * src1.Value;
                    var outerProd1 = src1._gradient[i] * src2._gradient[j];
                    var outerProd2 = src2._gradient[i] * src1._gradient[j];
                    retHess[i * n + j] = retHess[j * n + i] = combination + outerProd1 + outerProd2;
                }
            }
            return new GradVal(src1.Value * src2.Value, retGrad, retHess);
        }

        /*
            Linearly combines the two given derivative arrays using the given coefficients.
            1 Allocation.
        */
        private static double[] Combine(double[] src1, double coef1, double[] src2, double coef2)
        {
            // null derivatives mean all zero, so just scale the other one (null if both are null)
            if (src1 == null) return Scale(src2, coef2);
            if (src2 == null) return Scale(src1, coef1);
            if (src1.Length != src2.Length) throw new ArgumentException($"Double array of length {src1.Length} cannot be combined with double array of length {src2.Length}");
            // Do the scale and add here so that we only do 1 allocation instead of 4
            var ret = new double[src1.Length];
            for (int i = 0; i < ret.Length; i++) ret[i] = src1[i] * coef1 + src2[i] * coef2;
            return ret;
        }

        /*
            Scales the given matrix by the given coefficient.
            1 Allocation.
        */
        private static double[] Scale(double[] src, double coef)
        {
            if (src == null) return null;
            var ret = new double[src.Length];
            for (int i = 0; i < ret.Length; i++) ret[i] = src[i] * coef;
            return ret;
        }

        /*
            Element-wise add two vectors/matrices together.
            1 Allocation.
        */
        private static double[] Add(double[] src1, double[] src2)
        {
            if (src1 == null && src2 == null) return null;
            if (src1 == null) return (double[])src2.Clone();
            if (src2 == null) return (double[])src1.Clone();
            if (src1.Length != src2.Length) throw new ArgumentException($"Cannot add double array of length {src1.Length} to array of length {src2.Length}");
            var ret = new double[src1.Length];
            for (int i = 0; i < ret.Length; i++) ret[i] = src1[i] + src2[i];
            return ret;
        }

        /*
            Element-wise subtract two vectors/matrices.
            1 Allocation.
        */
        private static double[] Sub(double[] src1, double[] src2)
        {
            if (src1 == null && src2 == null) return null;
            if (src1 == null) return Scale(src2, -1);
            if (src2 == null) return (double[])src1.Clone();
            if (src1.Length != src2.Length) throw new ArgumentException($"Cannot subtract double array of length {src1.Length} to array of length {src2.Length}");
            var ret = new double[src1.Length];
            for (int i = 0; i < ret.Length; i++) ret[i] = src1[i] - src2[i];
            return ret;
        }

        /*
            Safely calculates the outer product of two vectors.
            1 Allocation.
        */
        private static double[] OuterProduct(double[] vec1, double[] vec2)
        {
            if (vec1 == null || vec2 == null) return null;

            var ret = new double[vec1.Length*vec2.Length];
            for (int i = 0; i < vec1.Length; i++)
                for (int j = 0; j < vec2.Length; j++)
                    ret[i * vec2.Length + j] = vec1[i] * vec2[j];

            return ret;
        }

        /*
            Applies chain rule in place
        */
        private static void ChainInPlace(double[] gradient, double[] hessian, double f, double df, double d2f)
        {
            // Hessian can't be null if gradient isn't null, and can't be defined if gradient isn't defined
            if (gradient == null) return;

            ScaleInPlace(gradient, df);

            for (int i = 0; i < gradient.Length; i++)
                for (int j = i; j < gradient.Length; j++)
                    hessian[i * gradient.Length + j] = hessian[j * gradient.Length + i] = gradient[i] * gradient[j] * d2f + hessian[i * gradient.Length + j] * df;
        }

        /*
            Scales gradient in place
        */
        private static void ScaleInPlace(double[] val, double coef)
        {
            if (val == null) return;

            for (int i = 0; i < val.Length; i++)
                val[i] *= coef;
        }

        /*
            Fused dot product to minimize allocations
            Assumes caller handles mismatched dimensions
        */
        internal static GradVal Dot(ReadOnlySpan<GradVal> a, ReadOnlySpan<GradVal> b, int inputDim)
        {
            if (a.Length != b.Length) throw new ArgumentException($"Cannot dot vectors of differing sizes {a.Length} and {b.Length}");
            if (a.Length == 0) return new GradVal(0);

            double value = 0;
            var gradient = inputDim == 0 ? null : new double[inputDim];
            var hessian = inputDim == 0 ? null : new double[inputDim*inputDim];
            var m = a.Length;
            var n = inputDim;

            double combination;
            double outerProd1;
            double outerProd2;
            bool aNull;
            bool bNull;

            for (int i = 0; i < m; i++)
            {
                aNull = a[i].Length == 0;
                bNull = b[i].Length == 0;

                if (aNull && bNull)
                {
                    value += a[i].Value * b[i].Value;
                    continue;
                }
                if (aNull)
                {
                    value += a[i].Value * b[i].Value;
                    for (int j = 0; j < n; j++)
                    {
                        gradient[j] += b[i]._gradient[j] * a[i].Value;
                        for (int k = j; k < n; k++)
                            hessian[j * n + k] += b[i]._hessian[j * n + k] * a[i].Value;
                    }
                    continue;
                }
                else if (bNull)
                {
                    value += a[i].Value * b[i].Value;
                    for (int j = 0; j < n; j++)
                    {
                        gradient[j] += a[i]._gradient[j] * b[i].Value;
                        for (int k = j; k < n; k++)
                            hessian[j * n + k] += a[i]._hessian[j * n + k] * b[i].Value;
                    }
                    continue;
                }

                if (a[i]._gradient.Length != b[i]._gradient.Length) throw new ArgumentException($"Cannot multiply GradVals from different input spaces of length {a[i]._gradient.Length} and {b[i]._gradient.Length}");

                value += a[i].Value * b[i].Value;
                for (int j = 0; j < n; j++)
                {
                    gradient[j] += b[i].Value * a[i]._gradient[j] + a[i].Value * b[i]._gradient[j];

                    for (int k = j; k < n; k++)
                    {
                        combination = a[i]._hessian[j * n + k] * b[i].Value + b[i]._hessian[j * n + k] * a[i].Value;
                        outerProd1 = a[i]._gradient[j] * b[i]._gradient[k];
                        outerProd2 = b[i]._gradient[j] * a[i]._gradient[k];
                        hessian[j * n + k] += combination + outerProd1 + outerProd2;
                    }
                }
            }

            for (int i = 0; i < n; i++)
                for (int j = i; j < n; j++)
                    hessian[j * n +  i] = hessian[i * n + j];

            return new GradVal(value, gradient, hessian);
        }
    }
}