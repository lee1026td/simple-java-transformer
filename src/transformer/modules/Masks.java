package transformer.modules;

import datastruct.Matrix;

public class Masks {

    public static Matrix makeCausalMask(int T) {
        Matrix res = new Matrix(T, T);
        for(int i=0;i<T;i++) {
            for(int j=i+1;j<T;j++) {
                res.set(i, j, -1e30);
            }
        }
        return res;
    }

    public static Matrix makePadMask(int[] ids, int padId) {
        int T = ids.length;
        Matrix res = new Matrix(T, T);
        for(int j=0;j<T;j++) {
            if(ids[j] == padId) {
                for(int i=0;i<T;i++) res.set(i, j, -1e30);
            }
        }
        return res;
    }

    public static Matrix makeCrossPadMask(int Tq, int[] keyIds, int padId) {
        int Tk = keyIds.length;
        Matrix res = new Matrix(Tq, Tk);

        for(int j=0;j<Tk;j++) {
            if(keyIds[j] == padId) {
                for(int i=0;i<Tq;i++) res.set(i, j, -1e30);
            }
        }

        return res;
    }
}
