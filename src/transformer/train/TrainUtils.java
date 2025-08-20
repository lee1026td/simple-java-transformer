package transformer.train;

import datastruct.Matrix;

public final class TrainUtils {
    private TrainUtils() {}

    public static int[] shiftRight(int[] targetIds, int bosId) {
        int T = targetIds.length;
        int[] inp = new int[T];

        inp[0] = bosId;
        System.arraycopy(targetIds, 0, inp, 1, T - 1);
        return inp;
    }

    public static Matrix toSparseLables(int[] targetIds) {

        // to (T, 1) vector
        Matrix res = new Matrix(targetIds.length, 1);
        for(int i=0;i<targetIds.length;i++) res.set(i, 0, targetIds[i]);
        return res;
    }

    /*
    public static double tokenAccuracy(Matrix logits, int[] targetIds, int padId, int eosId) {
        int T = logits.getRowDim(), V = logits.getColDim();
        int correct = 0, total = 0;

        for(int t=0;t<T;t++) {
            int y = targetIds[t];
            if(y == padId || y == eosId) continue;

            double max = -Double.MAX_VALUE;
            int arg = -1;

            for(int j=0;j<V;j++) {
                double v = logits.get(t, j);
                if(v > max) {
                    max = v;
                    arg = j;
                }
            }
            if(arg == y) correct++;
            total++;

        }
        return (total == 0) ? 0.0 : (double) correct / total;
    }

    public static int[] padTo(int[] ids, int maxLength, int padId, int eosId, boolean appendEOS) {
        int L = ids.length;
        int T = appendEOS ? L + 1 : L;
        int[] res = new int[maxLength];

        for(int i=0;i<L && i<maxLength;i++) {
            res[i] = ids[i];
        }

        if(appendEOS && T <= maxLength) res[L] = eosId;

        for(int i=T;i<maxLength;i++) {
            res[i] = padId;
        }

        return res;
    }

     */
}
