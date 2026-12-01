using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using MathNet.Numerics.LinearAlgebra;

namespace GradGraph
{
    /// <summary>
    /// An immutable vector of GradVals, used for the inputs and outputs of multivariate functions.
    /// Tracks how many inputs its elements depend on, and gives the Jacobian of the elements with respect to those inputs.
    /// </summary>
    public readonly struct GradVector : IEnumerable<GradVal>
    {
        private readonly GradVal[] Values;
        private readonly int _length;
        private readonly int _inputLength;
        internal ReadOnlySpan<GradVal> Span => Values;
        internal int InputLength => _inputLength;
        /// <summary>
        /// Length of the GradVector.
        /// </summary>
        public readonly int Length {get => _length;}

        /// <summary>
        /// Creates a new GradVector with new GradVals created from <paramref name="values"/>.
        /// All elements in <paramref name="values"/> are assumed to depend on each other and therefore have a gradient length of <paramref name="values"/>.Count().
        /// </summary>
        /// <param name="values">double values to hold</param>
        public GradVector(IEnumerable<double> values)
        {
            var arr = values.ToArray();
            Values = new GradVal[arr.Length];
            for (int i = 0; i < Values.Length; i++)
                Values[i] = new GradVal(arr, i);    // Passed as array to reduce amount of lazy selects
            _length = Values.Length;
            _inputLength = Values.Length;
        }
        
        /// <summary>
        /// Create a new Vector with the values of the given IEnumerable.
        /// Values are cloned, not referenced, to maintain gradient stability mid-function.
        /// </summary>
        /// <param name="values">The value Enumerable to be copied.</param>
        public GradVector(IEnumerable<GradVal> values)
        {
            var arr = values.ToArray();
            Values = arr;
            _length = Values.Length;
            _inputLength = GradMath.InputSize(arr);
        }

        /// <summary>
        /// Create a new vector with the given values.
        /// </summary>
        /// <param name="values">A collection of doubles to be held in the Vector</param>
        public GradVector(params double[] values)
        {
            Values = new GradVal[values.Length];
            _length = values.Length;
            _inputLength = values.Length;
            for (int i = 0; i < Values.Length; i++)
                Values[i] = new GradVal(values, i);
        }

        /// <summary>
        /// Creates a new GradVector that creates a copy of each element in <paramref name="values"/>.
        /// <b>Clones each value, and does not hold a reference.</b>
        /// </summary>
        /// <param name="values">Values to hold</param>
        public GradVector(params GradVal[] values)
        {
            Values = (GradVal[])values.Clone();
            _length = values.Length;
            _inputLength = GradMath.InputSize(values);
        }

        /// <summary>
        /// Creates a new GradVector that creates a copy of each element in <paramref name="toCopy"/>.
        /// <b>Clones the GradVector, and does not hold a reference.</b>
        /// </summary>
        /// <param name="toCopy">GradVector to copy</param>
        public GradVector(GradVector toCopy)
        {
            Values = (GradVal[])toCopy.Values.Clone();
            _length = Values.Length;
            _inputLength = GradMath.InputSize(toCopy);
        }

        /// <summary>
        /// Private constructor for static methods that can compute their own values to avoid an extra clone.
        /// </summary>
        /// <param name="values">Value array reference to be used in values.</param>
        /// <param name="length">Length of <paramref name="values"/></param>
        /// <param name="inputLength">Number of inputs each value depends on.</param>
        private GradVector(GradVal[] values, int length, int inputLength)
        {
            Values = values;
            _length = length;
            _inputLength = inputLength;
        }

        /// <summary>
        /// Allow array indexing of GradVectors.
        /// <b>Can only be used for getting, not setting.</b>
        /// </summary>
        /// <param name="index">Element index</param>
        /// <returns>Element at <paramref name="index"/></returns>
        public GradVal this[int index]
        {
            get => Values[index];
        }

        /// <summary>
        /// Use the gradient of each GradVal to build the Jacobian of the GradVector.
        /// Casts constant GradVals to the input space of non-constant values.
        /// </summary>
        /// <returns>Jacobian Matrix as a MathNet matrix of doubles</returns>
        /// <exception cref="InvalidOperationException">Thrown if the GradVector contains conflicting input spaces.</exception>
        public Matrix<double> GetJacobian()
        {
            if (_inputLength == 0) throw new InvalidOperationException("The Jacobian is undefined for non-differentiable expressions (vector of constants)");
            double[] jacMatrix = new double[_length * _inputLength];
            // Since we treat null derivatives as all 0s we don't throw before we get here, so we gotta make sure the matrix won't throw em
            for (int i = 0; i < _length; i++)
            {
                var gradient = Values[i].Gradient;
                // double[] zeros mem by default
                if (Values[i].Length != 0)
                    for (int j = 0; j < _inputLength; j++)
                        jacMatrix[j * _length + i] = gradient[j];
            }

            return Matrix<double>.Build.Dense(_length, _inputLength, jacMatrix);
        }

        /// <summary>
        /// Creates a new GradVector of <paramref name="size"/> of constants.
        /// Because they are constants, they contain a null gradient and Hessian to be cast at runtime. 
        /// </summary>
        /// <param name="size">The length of the GradVector to create</param>
        /// <returns>New GradVector of all constants</returns>
        public static GradVector Zeros(int size)
        {
            return new GradVector(new GradVal[size]);
        }

        /// <summary>
        /// Extends the GradVector with multiple extra GradVals.
        /// Maintains input space continuity.
        /// </summary>
        /// <param name="extension">The enumerable to append to the end of this GradVector</param>
        /// <returns>A new GradVector with the extension</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="extension"/> has a different input space from this GradVector</exception>
        public GradVector Extend(IEnumerable<GradVal> extension)
        {
            var arr = extension.ToArray();
            GradVal[] ret = new GradVal[Length + arr.Length];
            for (int i = 0; i < _length; i++)
                ret[i] = Values[i]; // We already know these are the same input length since they would've already been checked
            for (int i = _length; i < ret.Length; i++)
            {
                AssertInputLengthContinuity(arr[i - _length]);
                ret[i] = arr[i - _length];
            }

            // If this vector is all constants, the input size comes from the extension (InputSize also doesn't allow mixed sizes so that's chill)
            return new GradVector(ret, ret.Length, _inputLength != 0 ? _inputLength : GradMath.InputSize(arr));
        }

        /// <summary>
        /// Appends a new value to the end of the GradVector.
        /// Maintains input space continuity.
        /// </summary>
        /// <param name="value">Value to append</param>
        /// <returns>New Vector with the value appended</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="value"/> has a different input space from this GradVector</exception>
        public GradVector Append(GradVal value)
        {
            AssertInputLengthContinuity(value);
            GradVal[] ret = new GradVal[_length + 1];
            for (int i = 0; i < _length; i++)
                ret[i] = Values[i];
            ret[_length] = value;
            return new GradVector(ret, ret.Length, _inputLength != 0 ? _inputLength : value.Length);
        }

        /*
            Concatenates two Vectors together. Keeps Derivatives.
        */
        /// <summary>
        /// Concatenates two GradVectors together, keeping gradients and Hessians.
        /// Maintains input space continuity.
        /// </summary>
        /// <param name="vec1">Left GradVector to concatenate</param>
        /// <param name="vec2">Right GradVector to concatenate</param>
        /// <returns>A new GradVector that contains copies of all elements of <paramref name="vec1"/> on the left and <paramref name="vec2"/> on the right</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="vec1"/> has a different input space from <paramref name="vec2"/></exception>
        public static GradVector Concat(GradVector vec1, GradVector vec2)
        {
            vec1.AssertInputLengthContinuity(vec2);
            GradVal[] ret = new GradVal[vec1._length + vec2._length];
            for (int i = 0; i < vec1._length; i++)
                ret[i] = vec1.Values[i];
            for (int i = vec1._length; i < ret.Length; i++)
                ret[i] = vec2.Values[i - vec1._length];

            return new GradVector(ret, ret.Length, vec1._inputLength != 0 ? vec1._inputLength : vec2._inputLength);
        }

        /// <summary>
        /// Apply a function that transforms GradVal across the given GradVector.
        /// </summary>
        /// <param name="func">Function that takes in and outputs a GradVal to apply a singular transformation.</param>
        /// <returns>A new GradVector containing the transformed GradVals</returns>
        public GradVector Apply(Func<GradVal, GradVal> func) =>
            new GradVector(Values.Select(func));

        // Operator definitions for Vector-Vector operations. Does not include * or / since they aren't well defined generally, they are kept as seperate functions.
        /// <summary>
        /// Element-wise addition of two GradVectors.
        /// Preserves accurate gradients and Hessians.
        /// </summary>
        /// <param name="a">Left GradVector to add</param>
        /// <param name="b">Right GradVector to add</param>
        /// <returns>New GradVector with the values, gradients, and Hessians resulting from element-wise addition</returns>
        /// <exception cref="IndexOutOfRangeException">Thrown if the two GradVectors are not the same length</exception>
        /// <exception cref="ArgumentException">Thrown if the two GradVectors depend on different numbers of inputs</exception>
        public static GradVector operator +(GradVector a, GradVector b) => LinearCombine(a, 1, b, 1);
        /// <summary>
        /// Element-wise subtraction of two GradVectors.
        /// Preserves accurate gradients and Hessians.
        /// </summary>
        /// <param name="a">GradVector to get subtracted from</param>
        /// <param name="b">GradVector to subtract</param>
        /// <returns>New GradVector with the values, gradients, and Hessians resulting from element-wise subtraction</returns>
        /// <exception cref="IndexOutOfRangeException">Thrown if the two GradVectors are not the same length</exception>
        /// <exception cref="ArgumentException">Thrown if the two GradVectors depend on different numbers of inputs</exception>
        public static GradVector operator -(GradVector a, GradVector b) => LinearCombine(a, 1, b, -1);

        // Operator definitions for scalar operations.
        /// <summary>
        /// Multiply every element of a GradVector by a constant.
        /// Preserves accurate gradients and Hessians.
        /// </summary>
        /// <param name="a">GradVector to be scalar multiplied</param>
        /// <param name="b">Constant to multiply by</param>
        /// <returns>New GradVector with the values, gradients, and Hessians resulting from scalar multiplication</returns>
        public static GradVector operator *(GradVector a, double b) => Scale(a, b);
        /// <summary>
        /// Multiply every element of a GradVector by a constant.
        /// Preserves accurate gradients and Hessians.
        /// </summary>
        /// <param name="a">Constant to multiply by</param>
        /// <param name="b">GradVector to be scalar multiplied</param>
        /// <returns>New GradVector with the values, gradients, and Hessians resulting from scalar multiplication</returns>
        public static GradVector operator *(double a, GradVector b) => Scale(b, a);

        /// <summary>
        /// Divide every element of a GradVector by a constant.
        /// Preserves accurate gradients and Hessians.
        /// </summary>
        /// <param name="a">GradVector to be scalar divided</param>
        /// <param name="b">Constant to divide by</param>
        /// <returns>New GradVector with the values, gradients, and Hessians resulting from scalar division</returns>
        public static GradVector operator /(GradVector a, double b) => Scale(a, 1.0/b);

        // Implement the enumerator functions
        /// <summary>
        /// Returns an enumerator that iterates through the collection.
        /// </summary>
        /// <returns>An enumerator that can be used to iterate through the collection.</returns>
        public IEnumerator<GradVal> GetEnumerator()
        {
            return ((IEnumerable<GradVal>)Values).GetEnumerator(); ;
        }

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }

        /// <summary>
        /// Assert that <paramref name="val"/> has a gradient that same length as GradVector input.
        /// If <paramref name="val"/> is a constant (thus a 0 gradient) then the check passes.
        /// </summary>
        /// <param name="val">GradVal to be added to the GradVector.</param>
        /// <exception cref="ArgumentException">Thrown if GradVal.Length (gradient size) is defined and not equal to _inputLength.</exception>
        private void AssertInputLengthContinuity(in GradVal val)
        {
            if (_inputLength != 0 && val.Length != 0 && _inputLength != val.Length) throw new ArgumentException($"Cannot add Cannot add GradVal with gradient size: {val.Length} to GradVector of input size: {_inputLength}");
        }

        /// <summary>
        /// Assert that the _inputLength of <paramref name="vec"/> is equivalent to this _inputLength.
        /// If <paramref name="vec"/> has _inputLength of 0 (composed of only constants) then the check passes.
        /// </summary>
        /// <param name="vec">GradVec to be checked against.</param>
        /// /// <exception cref="ArgumentException">Thrown if GradVal.Length (gradient size) is defined and not equal to _inputLength.</exception>
        private void AssertInputLengthContinuity(in GradVector vec)
        {
            if (_inputLength != 0 && vec._inputLength != 0 && _inputLength != vec._inputLength) throw new ArgumentException($"Cannot combine two GradVectors of different input sizes: {_inputLength} and {vec._inputLength}");
        }

        /*
            Creates a new Vector containing the linear combination of the two given vectors.
        */
        private static GradVector LinearCombine(GradVector a, double aCoef, GradVector b, double bCoef)
        {
            if (a._length != b._length) throw new IndexOutOfRangeException($"Vector of length {a._length} cannot be combined with vector of length {b._length}");
            a.AssertInputLengthContinuity(b);

            // Make a whole new vector so we don't mess up the grad graph
            GradVal[] ret = new GradVal[a._length];
            for (int i = 0; i < ret.Length; i++)
                ret[i] = a.Values[i] * aCoef + b.Values[i] * bCoef;
            return new GradVector(ret, ret.Length, a._inputLength != 0 ? a._inputLength : b._inputLength);
        }

        /*
            Creates a new Vector containing the values of the given vector scaled by the given coefficient.
        */
        private static GradVector Scale(GradVector a, double coef)
        {
            // We create a copy of each value so we don't risk changing the gradient graph with scaling
            GradVal[] ret = new GradVal[a._length];
            for (int i = 0; i < ret.Length; i++)
            {
                ret[i] = a.Values[i] * coef;
            }
            return new GradVector(ret, ret.Length, a._inputLength);
        }

        /// <summary>
        /// A static factory to create a new GradVector of only constants.
        /// Constants mean that they have a 0 gradient.
        /// Input size of zero gradients is determined at runtime and thus not needed.
        /// </summary>
        /// <param name="values">A list of doubles that depend on no other values in the space.</param>
        /// <returns>A new GradVector of constants (0 gradient)</returns>
        public static GradVector Constants(params double[] values)
        {
            GradVal[] vals = new GradVal[values.Length];
            for (int i = 0; i < vals.Length; i++) vals[i] = new GradVal(values[i]);
            return new GradVector(vals, vals.Length, 0);
        }

        /// <summary>
        /// A static factory to create a new GradVector of only constants.
        /// Constants mean that they have a 0 gradient.
        /// Input size of zero gradients is determined at runtime and thus not needed.
        /// </summary>
        /// <param name="values">A list of doubles that depend on no other values in the space.</param>
        /// <returns>A new GradVector of constants (0 gradient)</returns>
        public static GradVector Constants(IEnumerable<double> values) =>
            Constants(values.ToArray());
    }
}